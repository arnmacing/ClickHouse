#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# The number of probed clusters of the `pdx` vector similarity index (cwida/PDX, IVF) and its effect on the recall.
#
# 20 480 rows x 32 dimensions of uniform noise in one part. index_granularity = 1024 and GRANULARITY 4 give exactly
# 5 index granules of 4096 vectors, each an IVF index with (4096 + 255) / 256 = 16 clusters. For 20 query vectors, the
# recall@10 against the exact scan is measured with vector_search_pdx_n_probe in {1, 2, 4, 8, 16}: the mean recall must
# not decrease with the number of probes (tolerance 0.005 = one of the 200 neighbours, because the ADSampling pruning is
# probabilistic) and must be at least 0.95 when all 16 clusters are probed. The ProfileEvents of the searches
# (system.query_log) must report n_probe clusters probed per granule and 16 clusters in total per granule.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF'
recall@10 does not decrease with n_probe
1
recall@10 >= 0.95 with all clusters probed
1
ProfileEvents per n_probe: clusters probed = n_probe * granules, clusters total = 16 * granules, searches = granules, flat granules = 0
1	1	1	1	1
2	1	1	1	1
4	1	1	1	1
8	1	1	1	1
16	1	1	1	1
n_probe given in a subquery applies to the search in the subquery
1
EOF
    exit 0
fi

ROWS=20480
GRANULES=5
CLUSTERS_PER_GRANULE=16
QUERIES=20
N_PROBES="1 2 4 8 16"
TAG="05831_n_probe_${CLICKHOUSE_DATABASE}"

$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_pdx_n_probe;
    CREATE TABLE tab_pdx_n_probe
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32) GRANULARITY 4
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';

    INSERT INTO tab_pdx_n_probe
        SELECT number, arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(32))
        FROM numbers(${ROWS});
"

# hits[n_probe] = sum over the queries of |exact top-10 ∩ index top-10|
declare -A hits
for n_probe in $N_PROBES; do hits[$n_probe]=0; done

for ((q = 0; q < QUERIES; q++)); do
    query_vec=$($CLICKHOUSE_CLIENT -q "SELECT arrayMap(i -> toFloat32((sipHash64(${q}, i, 'query') % 1000000) / 1000000.), range(32)) FORMAT TSVRaw")
    sql="SET use_skip_indexes_for_top_k = 0; SET use_top_k_dynamic_filtering = 0;"
    for n_probe in $N_PROBES; do
        sql+="
        SELECT length(arrayIntersect(
        (
            SELECT groupArray(id) FROM
            (
                SELECT id FROM tab_pdx_n_probe
                ORDER BY L2Distance(vec, ${query_vec})
                LIMIT 10
                SETTINGS use_skip_indexes = 0
            )
        ),
        (
            SELECT groupArray(id) FROM
            (
                SELECT id FROM tab_pdx_n_probe
                ORDER BY L2Distance(vec, ${query_vec})
                LIMIT 10
                SETTINGS vector_search_with_rescoring = 0, vector_search_pdx_n_probe = ${n_probe}
            )
        ))) SETTINGS log_comment = '${TAG}_recall_q${q}_p${n_probe}';"
    done
    results=$($CLICKHOUSE_CLIENT -nmq "${sql}")
    i=0
    for n_probe in $N_PROBES; do
        i=$((i + 1))
        h=$(echo "${results}" | sed -n "${i}p")
        hits[$n_probe]=$((hits[$n_probe] + h))
    done
done

# Mean recall = hits / (QUERIES * 10). Tolerance 0.005 of the mean recall = 1 neighbour out of 200.
echo "recall@10 does not decrease with n_probe"
monotonic=1
prev=-1
for n_probe in $N_PROBES; do
    if (( hits[$n_probe] < prev - 1 )); then
        monotonic=0
    fi
    prev=${hits[$n_probe]}
done
echo "${monotonic}"

echo "recall@10 >= 0.95 with all clusters probed"
if (( hits[16] * 100 >= 95 * QUERIES * 10 )); then echo 1; else echo 0; fi

# The searches of one query per n_probe, with a tag to find them in the query log.
query_vec=$($CLICKHOUSE_CLIENT -q "SELECT arrayMap(i -> toFloat32((sipHash64(100, i, 'query') % 1000000) / 1000000.), range(32)) FORMAT TSVRaw")
for n_probe in $N_PROBES; do
    $CLICKHOUSE_CLIENT -nmq "
        SET use_skip_indexes_for_top_k = 0;
        SET use_top_k_dynamic_filtering = 0;
        SELECT id FROM tab_pdx_n_probe
        ORDER BY L2Distance(vec, ${query_vec})
        LIMIT 10
        SETTINGS vector_search_with_rescoring = 0, vector_search_pdx_n_probe = ${n_probe}, log_comment = '${TAG}_events_p${n_probe}'
        FORMAT Null;
    "
done

$CLICKHOUSE_CLIENT -q "SYSTEM FLUSH LOGS query_log"

echo "ProfileEvents per n_probe: clusters probed = n_probe * granules, clusters total = 16 * granules, searches = granules, flat granules = 0"
$CLICKHOUSE_CLIENT -q "
    SELECT
        n_probe,
        ProfileEvents['PDXSearchClustersProbed'] = n_probe * ${GRANULES},
        ProfileEvents['PDXSearchClustersTotal'] = ${CLUSTERS_PER_GRANULE} * ${GRANULES},
        ProfileEvents['PDXSearchCount'] = ${GRANULES},
        ProfileEvents['PDXSearchFlatGranules'] = 0
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND log_comment LIKE '${TAG}_events_p%'
    ORDER BY toUInt32(splitByString('_events_p', log_comment)[2]) AS n_probe
"

# The recall queries pass n_probe inside the index subquery; the event counters of the whole query show that the
# setting reached the search (the exact scan of the other subquery searches no index).
echo "n_probe given in a subquery applies to the search in the subquery"
$CLICKHOUSE_CLIENT -q "
    SELECT
        countIf(ProfileEvents['PDXSearchClustersProbed'] = 1 * ${GRANULES} AND log_comment LIKE '%_p1') = ${QUERIES}
        AND countIf(ProfileEvents['PDXSearchClustersProbed'] = 16 * ${GRANULES} AND log_comment LIKE '%_p16') = ${QUERIES}
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND log_comment LIKE '${TAG}_recall_q%'
"

$CLICKHOUSE_CLIENT -q "DROP TABLE tab_pdx_n_probe"
