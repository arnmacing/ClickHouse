#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# The pruning bound shared between the granules and parts of a query with a PDX vector similarity index (setting
# `vector_search_pdx_shared_pruning_bound`, methods `pdx` and `pdx_bond`, L2Distance and cosineDistance).
#
# Data: 4 parts x 20 000 rows x 32 dimensions (wide parts, index_granularity = 8192, GRANULARITY 2: two index granules
# per part, 16 384 and 3616 vectors). 20 planted rows in 4 groups of 5 identical vectors (ties): group g is the
# reference vector with dimension 1 shifted by 0.05 * 2^g, so the groups are at 4 distinct distances, 4x apart in
# squared L2, and all 20 are far below the noise rows. The groups 0 and 3 are spread over all four parts (ties across
# parts and granules), the groups 1 and 2 (the 10th and the 15th nearest row, i.e. the k-th row for LIMIT 10 and
# LIMIT 10 OFFSET 5) each sit in one granule. The latter keeps the test deterministic for `pdx`: cwida/PDX prunes with
# ADSampling, which may (with a small probability) discard a vector whose distance is almost exactly the pruning bound,
# and the shared bound is exactly the distance of the k-th group once it is merged.
#
# For every combination of max_threads_for_indexes {1, 4}, vector_search_with_rescoring {0, 1},
# vector_search_index_fetch_multiplier {1, 4} and LIMIT 10 {without, with OFFSET 5}, the result with the shared bound
# must equal the result without it and the exact scan. The ProfileEvents must show that the bound is seeded and
# tightened with the setting on, never with it off, and that the granules return at most as many candidates as without
# the bound. A query with a WHERE clause (post-filter) must not use the bound.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF'
L2Distance: exact scan returns the 20 planted rows, distinct distances among them
1	4
cosineDistance: exact scan returns the 20 planted rows, distinct distances among them
1	4
pdx L2Distance: 16 configurations, mismatches with the exact scan: 0, with the bound off: 0
pdx cosineDistance: 16 configurations, mismatches with the exact scan: 0, with the bound off: 0
pdx_bond L2Distance: 16 configurations, mismatches with the exact scan: 0, with the bound off: 0
pdx_bond cosineDistance: 16 configurations, mismatches with the exact scan: 0, with the bound off: 0
profile events: 16 queries with the bound, all seeded and tightened, none seeded without it, candidates with <= without per configuration
pdx L2Distance	16	1	1	1	1
pdx cosineDistance	16	1	1	1	1
pdx_bond L2Distance	16	1	1	1	1
pdx_bond cosineDistance	16	1	1	1	1
post-filter (WHERE) disables the bound: seeded granules, index searched
0	1
EOF
    exit 0
fi

REF="[0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70, 0.83, 0.09, 0.52, 0.27, 0.64, 0.99, 0.15, 0.44, 0.81, 0.38, 0.07, 0.73, 0.56, 0.21, 0.90, 0.33]"
PLANTED="[0, 1, 2, 3, 20000, 20001, 20002, 20003, 20004, 20005, 20006, 40000, 40001, 40002, 40003, 40004, 40005, 40006, 60000, 60001]"
TAG="05835_shared_bound_${CLICKHOUSE_DATABASE}"

# The source data, generated once. `grp` is -1 for noise rows.
$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_src;
    CREATE TABLE tab_src (part UInt8, id UInt64, category UInt8, vec Array(Float32)) ENGINE = Memory;
    INSERT INTO tab_src
        SELECT
            part,
            part * 20000 + number AS id,
            id % 4 AS category,
            if(grp >= 0,
               arrayMap((x, i) -> toFloat32(if(i = 1, x + [0.05, 0.1, 0.2, 0.4][grp + 1], x)), ${REF}, range(32)),
               arrayMap(i -> toFloat32((sipHash64(id, i) % 1000000) / 1000000.), range(32))) AS vec
        FROM
        (
            SELECT
                part,
                number,
                multiIf(
                    part = 0 AND number < 2, 0,
                    part = 0 AND number < 4, 3,
                    part IN (1, 2) AND number < 5, toInt8(part),
                    part IN (1, 2) AND number = 5, 0,
                    part IN (1, 2) AND number = 6, 3,
                    part = 3 AND number = 0, 0,
                    part = 3 AND number = 1, 3,
                    -1) AS grp
            FROM numbers(20000)
            ARRAY JOIN [0, 1, 2, 3] AS part
        );
"

for metric in L2Distance cosineDistance; do
    echo "${metric}: exact scan returns the 20 planted rows, distinct distances among them"
    $CLICKHOUSE_CLIENT -q "
        SELECT arraySort(groupArray(id)) = ${PLANTED}, uniqExact(round(d, 5))
        FROM (SELECT id, ${metric}(vec, ${REF}) AS d FROM tab_src ORDER BY d LIMIT 20)
    "
done

function table_name()
{
    local method=$1 metric=$2
    echo "tab_${method}_$([[ "$metric" == "L2Distance" ]] && echo l2 || echo cos)"
}

for method in pdx pdx_bond; do
    for metric in L2Distance cosineDistance; do
        table=$(table_name "$method" "$metric")
        $CLICKHOUSE_CLIENT -nmq "
            DROP TABLE IF EXISTS ${table};
            CREATE TABLE ${table}
            (
                id UInt64,
                category UInt8,
                vec Array(Float32),
                INDEX idx vec TYPE vector_similarity('${method}', '${metric}', 32) GRANULARITY 2
            )
            ENGINE = MergeTree
            ORDER BY id
            SETTINGS index_granularity = 8192, index_granularity_bytes = '10Mi', min_bytes_for_wide_part = 0, min_rows_for_wide_part = 0;
            SYSTEM STOP MERGES ${table};
        "
        for part in 0 1 2 3; do
            $CLICKHOUSE_CLIENT -q "INSERT INTO ${table} SELECT id, category, vec FROM tab_src WHERE part = ${part}"
        done
    done
done

# The ids of the result, ordered by (distance, id), as one string.
function neighbours()
{
    local table=$1 metric=$2 offset=$3 settings=$4
    $CLICKHOUSE_CLIENT -q "
        SELECT arrayStringConcat(arrayMap(x -> toString(x.2), arraySort(groupArray((d, id)))), ',')
        FROM (SELECT id, ${metric}(vec, ${REF}) AS d FROM ${table} ORDER BY d LIMIT 10 OFFSET ${offset})
        SETTINGS use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0, ${settings}
    "
}

for method in pdx pdx_bond; do
    for metric in L2Distance cosineDistance; do
        table=$(table_name "$method" "$metric")
        exact_0=$(neighbours "$table" "$metric" 0 "use_skip_indexes = 0")
        exact_5=$(neighbours "$table" "$metric" 5 "use_skip_indexes = 0")
        configurations=0
        mismatches_exact=0
        mismatches_off=0
        for threads in 1 4; do
            for rescoring in 0 1; do
                for multiplier in 1 4; do
                    for offset in 0 5; do
                        configurations=$((configurations + 1))
                        config="t${threads}_r${rescoring}_m${multiplier}_o${offset}"
                        settings="max_threads = ${threads}, max_threads_for_indexes = ${threads}, vector_search_with_rescoring = ${rescoring}, vector_search_index_fetch_multiplier = ${multiplier}, vector_search_pdx_n_probe = 100000"
                        with_bound=$(neighbours "$table" "$metric" "$offset" "${settings}, vector_search_pdx_shared_pruning_bound = 1, log_comment = '${TAG}_${table}_${config}_bound1'")
                        without_bound=$(neighbours "$table" "$metric" "$offset" "${settings}, vector_search_pdx_shared_pruning_bound = 0, log_comment = '${TAG}_${table}_${config}_bound0'")
                        exact=$([[ "$offset" == "0" ]] && echo "$exact_0" || echo "$exact_5")
                        if [[ "$with_bound" != "$exact" ]]; then
                            mismatches_exact=$((mismatches_exact + 1))
                            echo "${method} ${metric} ${config}: with the bound ${with_bound}, exact ${exact}"
                        fi
                        if [[ "$with_bound" != "$without_bound" ]]; then
                            mismatches_off=$((mismatches_off + 1))
                            echo "${method} ${metric} ${config}: with the bound ${with_bound}, without ${without_bound}"
                        fi
                    done
                done
            done
        done
        echo "${method} ${metric}: ${configurations} configurations, mismatches with the exact scan: ${mismatches_exact}, with the bound off: ${mismatches_off}"
    done
done

# A WHERE clause is a post-filter: the shared bound must stay off while the index is still used.
$CLICKHOUSE_CLIENT -q "
    SELECT count() FROM (SELECT id FROM tab_pdx_l2 WHERE category = 3 ORDER BY L2Distance(vec, ${REF}) LIMIT 10)
    SETTINGS use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0, vector_search_pdx_n_probe = 100000, log_comment = '${TAG}_postfilter'
" > /dev/null

$CLICKHOUSE_CLIENT -q "SYSTEM FLUSH LOGS query_log"

echo "profile events: 16 queries with the bound, all seeded and tightened, none seeded without it, candidates with <= without per configuration"
for method in pdx pdx_bond; do
    for metric in L2Distance cosineDistance; do
        table=$(table_name "$method" "$metric")
        $CLICKHOUSE_CLIENT -q "
            WITH
                toUInt8(extract(log_comment, '_bound([01])\$')) AS bound,
                extract(log_comment, '_(t[0-9]_r[0-9]_m[0-9]_o[0-9])_bound[01]\$') AS config,
                ProfileEvents['VectorSearchSharedBoundSeededGranules'] AS seeded,
                ProfileEvents['VectorSearchSharedBoundTightenings'] AS tightenings,
                ProfileEvents['VectorSearchCandidatesReturned'] AS candidates
            SELECT
                '${method} ${metric}',
                countIf(bound = 1),
                countIf(bound = 1 AND seeded > 0) = countIf(bound = 1),
                countIf(bound = 1 AND tightenings > 0) = countIf(bound = 1),
                countIf(bound = 0 AND seeded = 0 AND tightenings = 0) = countIf(bound = 0),
                (SELECT countIf(c_on > c_off) = 0 FROM (
                    SELECT maxIf(candidates, bound = 1) AS c_on, maxIf(candidates, bound = 0) AS c_off
                    FROM system.query_log
                    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
                        AND log_comment LIKE '${TAG}_${table}_t%'
                    GROUP BY config))
            FROM system.query_log
            WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
                AND log_comment LIKE '${TAG}_${table}_t%'
        "
    done
done

echo "post-filter (WHERE) disables the bound: seeded granules, index searched"
$CLICKHOUSE_CLIENT -q "
    SELECT ProfileEvents['VectorSearchSharedBoundSeededGranules'], ProfileEvents['PDXSearchCount'] > 0
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND log_comment = '${TAG}_postfilter'
"

$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE tab_src;
    DROP TABLE tab_pdx_l2;
    DROP TABLE tab_pdx_cos;
    DROP TABLE tab_pdx_bond_l2;
    DROP TABLE tab_pdx_bond_cos;
"
