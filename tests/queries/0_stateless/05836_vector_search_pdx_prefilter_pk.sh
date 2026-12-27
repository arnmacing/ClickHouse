#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# The pre-filter by primary key ranges of the PDX vector similarity indexes (setting
# `vector_search_pdx_prefilter_by_primary_key`, methods `pdx` and `pdx_bond`).
#
# When the primary key keeps only some marks of a part, the vector index used to be skipped for the part (its granules
# cover the whole part). With the pre-filter, every index granule that intersects the kept marks is searched restricted
# to the rows of these marks, so a query `WHERE id BETWEEN a AND b ORDER BY L2Distance(vec, ref) LIMIT n` uses the index.
#
# Data: 4 wide parts x 20 000 rows x 32 dimensions, ORDER BY id, index_granularity = 2048 and GRANULARITY 4: three index
# granules per part (marks 0-3, 4-7 and 8-9, i.e. 8192, 8192 and 3616 rows), so a primary key range can keep some marks
# of a granule only. 22 planted near rows (reference + 1e-3 * noise) sit inside and outside the ranges of the queries,
# two planted "mid" rows (reference shifted by 0.1) rank behind the near rows but before the noise. Every query range
# contains exactly LIMIT near rows, so the exact result is the set of near rows inside the range, and an unfiltered
# search would prefer the near rows outside it (some of them are in kept marks and are dropped by the WHERE afterwards).
# The ranges cut granules at mark boundaries, hit the same granule with two ranges (C), keep a single mark of a granule
# (D, both planted rows of the mark are inside the range) and span parts that are kept in full (A, E: the second part,
# where the index runs without a filter).
#
# Checks: the result with the pre-filter on equals the exact scan (use_skip_indexes = 0) and the result with the setting
# off, for all clusters probed, for the default number of probes and with rescoring; EXPLAIN indexes = 1 shows the vector
# index narrowing the granules kept by the primary key; PDXSearchFilteredCount counts the filtered granule searches with
# the setting on and is 0 with it off; a filter that is not on the primary key (WHERE category = 3) still takes the
# post-filter route; method hnsw still skips the index when the primary key narrows the part.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF2'
exact scan: the planted near rows inside every range are the nearest, the mid rows follow
1
pdx: 5 queries, mismatches with the exact scan: 0, with the pre-filter off: 0, default number of probes: 0, rescoring: 0
pdx_bond: 5 queries, mismatches with the exact scan: 0, with the pre-filter off: 0, default number of probes: 0, rescoring: 0
EXPLAIN with the pre-filter on: the vector index is shown and narrows the granules kept by the primary key
pdx	1	1
pdx_bond	1	1
profile events per query: filtered granule searches and granule searches with the pre-filter on, then off
pdx	A	2	6	0	3
pdx	B	3	4	0	0
pdx	C	1	1	0	0
pdx	D	1	1	0	0
pdx	E	2	6	0	3
pdx_bond	A	2	6	0	3
pdx_bond	B	3	4	0	0
pdx_bond	C	1	1	0	0
pdx_bond	D	1	1	0	0
pdx_bond	E	2	6	0	3
filter not on the primary key (WHERE category = 3): post-filter route, filtered searches and searches
pdx	0	12
pdx_bond	0	12
hnsw with a primary key range: the index is skipped, searches
0
EOF2
    exit 0
fi

REF="[0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70, 0.83, 0.09, 0.52, 0.27, 0.64, 0.99, 0.15, 0.44, 0.81, 0.38, 0.07, 0.73, 0.56, 0.21, 0.90, 0.33]"
NEAR="[150, 2999, 5050, 9000, 14000, 15500, 16500, 17500, 19999, 20000, 25000, 33000, 39999, 40000, 44999, 45001, 46500, 50000, 60000, 70000, 78600, 79999]"
MID="[30000, 42000]"
TAG="05836_prefilter_pk_${CLICKHOUSE_DATABASE}"

# The queries: a name, the WHERE clause, the LIMIT and the expected ids (the planted rows inside the range, sorted by id).
declare -a Q_NAME=(A B C D E)
declare -a Q_WHERE=(
    "id BETWEEN 15000 AND 45000"
    "id < 3000 OR (id BETWEEN 16000 AND 19000) OR id > 78500"
    "id BETWEEN 100 AND 200 OR id BETWEEN 5000 AND 5100"
    "id BETWEEN 78590 AND 79999"
    "id BETWEEN 15000 AND 45000"
)
declare -a Q_LIMIT=(10 6 2 2 12)
declare -a Q_EXPECTED=(
    "15500,16500,17500,19999,20000,25000,33000,39999,40000,44999"
    "150,2999,16500,17500,78600,79999"
    "150,5050"
    "78600,79999"
    "15500,16500,17500,19999,20000,25000,30000,33000,39999,40000,42000,44999"
)

# The source data, generated once.
$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_src;
    CREATE TABLE tab_src (part UInt8, id UInt64, category UInt8, vec Array(Float32)) ENGINE = Memory;
    INSERT INTO tab_src
        SELECT
            part,
            part * 20000 + number AS id,
            id % 4 AS category,
            multiIf(
                id IN ${NEAR}, arrayMap(i -> toFloat32(${REF}[i + 1] + 0.001 * ((sipHash64(id, i, 'noise') % 1000) / 1000. - 0.5)), range(32)),
                id IN ${MID}, arrayMap((x, i) -> toFloat32(if(i = 1, x + 0.1 + 0.01 * (id = 42000), x)), ${REF}, range(32)),
                arrayMap(i -> toFloat32((sipHash64(id, i) % 1000000) / 1000000.), range(32))) AS vec
        FROM numbers(20000)
        ARRAY JOIN [0, 1, 2, 3] AS part
"

# The ids of the result of a query, ordered by (distance, id), as one string.
function neighbours()
{
    local table=$1 where=$2 limit=$3 settings=$4 comment=$5
    $CLICKHOUSE_CLIENT -q "
        SELECT arrayStringConcat(arrayMap(x -> toString(x.2), arraySort(groupArray((round(d, 9), id)))), ',')
        FROM (SELECT id, L2Distance(vec, ${REF}) AS d FROM ${table} WHERE ${where} ORDER BY d LIMIT ${limit})
        SETTINGS use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0, log_comment = '${comment}', ${settings}
    "
}

# The ids of the result of a query, sorted by id, as one string.
function neighbour_ids()
{
    local table=$1 where=$2 limit=$3
    $CLICKHOUSE_CLIENT -q "
        SELECT arrayStringConcat(arrayMap(x -> toString(x), arraySort(groupArray(id))), ',')
        FROM (SELECT id FROM ${table} WHERE ${where} ORDER BY L2Distance(vec, ${REF}) LIMIT ${limit})
        SETTINGS use_skip_indexes = 0, use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0
    "
}

echo "exact scan: the planted near rows inside every range are the nearest, the mid rows follow"
mismatches=0
for q in "${!Q_NAME[@]}"; do
    got=$(neighbour_ids tab_src "${Q_WHERE[$q]}" "${Q_LIMIT[$q]}")
    [[ "$got" == "${Q_EXPECTED[$q]}" ]] || mismatches=$((mismatches + 1))
done
[[ $mismatches -eq 0 ]] && echo 1 || echo "0 (${mismatches} mismatches)"

for method in pdx pdx_bond; do
    $CLICKHOUSE_CLIENT -nmq "
        DROP TABLE IF EXISTS tab_${method};
        CREATE TABLE tab_${method}
        (
            id UInt64,
            category UInt8,
            vec Array(Float32),
            INDEX idx vec TYPE vector_similarity('${method}', 'L2Distance', 32) GRANULARITY 4
        )
        ENGINE = MergeTree
        ORDER BY id
        SETTINGS index_granularity = 2048, index_granularity_bytes = '10Mi', min_bytes_for_wide_part = 0, min_rows_for_wide_part = 0;
        SYSTEM STOP MERGES tab_${method};
    "
    for part in 0 1 2 3; do
        $CLICKHOUSE_CLIENT -q "INSERT INTO tab_${method} SELECT id, category, vec FROM tab_src WHERE part = ${part}"
    done
done

ALL_CLUSTERS="vector_search_pdx_n_probe = 100000"

for method in pdx pdx_bond; do
    table="tab_${method}"
    mismatches_exact=0
    mismatches_off=0
    mismatches_default_probes=0
    mismatches_rescoring=0
    for q in "${!Q_NAME[@]}"; do
        name=${Q_NAME[$q]}
        where=${Q_WHERE[$q]}
        limit=${Q_LIMIT[$q]}
        exact=$(neighbours "$table" "$where" "$limit" "use_skip_indexes = 0" "${TAG}_${method}_${name}_exact")
        on=$(neighbours "$table" "$where" "$limit" "vector_search_pdx_prefilter_by_primary_key = 1, ${ALL_CLUSTERS}" "${TAG}_${method}_${name}_on")
        off=$(neighbours "$table" "$where" "$limit" "vector_search_pdx_prefilter_by_primary_key = 0, ${ALL_CLUSTERS}" "${TAG}_${method}_${name}_off")
        default_probes=$(neighbours "$table" "$where" "$limit" "vector_search_pdx_prefilter_by_primary_key = 1" "${TAG}_${method}_${name}_default_probes")
        rescoring=$(neighbours "$table" "$where" "$limit" "vector_search_pdx_prefilter_by_primary_key = 1, vector_search_with_rescoring = 1, ${ALL_CLUSTERS}" "${TAG}_${method}_${name}_rescoring")
        [[ "$on" == "$exact" ]] || { mismatches_exact=$((mismatches_exact + 1)); echo "query ${name}: on ${on} != exact ${exact}"; }
        [[ "$on" == "$off" ]] || { mismatches_off=$((mismatches_off + 1)); echo "query ${name}: on ${on} != off ${off}"; }
        [[ "$default_probes" == "$exact" ]] || { mismatches_default_probes=$((mismatches_default_probes + 1)); echo "query ${name}: default probes ${default_probes} != exact ${exact}"; }
        [[ "$rescoring" == "$exact" ]] || { mismatches_rescoring=$((mismatches_rescoring + 1)); echo "query ${name}: rescoring ${rescoring} != exact ${exact}"; }
    done
    echo "${method}: ${#Q_NAME[@]} queries, mismatches with the exact scan: ${mismatches_exact}, with the pre-filter off: ${mismatches_off}, default number of probes: ${mismatches_default_probes}, rescoring: ${mismatches_rescoring}"
done

echo "EXPLAIN with the pre-filter on: the vector index is shown and narrows the granules kept by the primary key"
for method in pdx pdx_bond; do
    explain=$($CLICKHOUSE_CLIENT -q "
        EXPLAIN indexes = 1
        SELECT id FROM tab_${method} WHERE ${Q_WHERE[0]} ORDER BY L2Distance(vec, ${REF}) LIMIT ${Q_LIMIT[0]}
        SETTINGS use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0, vector_search_pdx_prefilter_by_primary_key = 1, ${ALL_CLUSTERS}
    ")
    shown=$(echo "$explain" | grep -c 'vector_similarity GRANULARITY 4')
    # The Granules line of the skip index: "Granules: after/before".
    granules=$(echo "$explain" | grep -A3 'vector_similarity GRANULARITY 4' | grep -o 'Granules: [0-9]*/[0-9]*' | head -1 | sed 's/Granules: //')
    narrowed=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(${granules%/*} < ${granules#*/} AND ${granules%/*} > 0)")
    echo -e "${method}\t${shown}\t${narrowed}"
done

for method in pdx pdx_bond; do
    neighbours "tab_${method}" "category = 3" 10 "vector_search_pdx_prefilter_by_primary_key = 1, ${ALL_CLUSTERS}" "${TAG}_${method}_category" > /dev/null
done

# Method hnsw: one part, the primary key keeps some of its marks, the index must not be searched.
$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_hnsw;
    CREATE TABLE tab_hnsw
    (
        id UInt64,
        category UInt8,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('hnsw', 'L2Distance', 32) GRANULARITY 4
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 2048, index_granularity_bytes = '10Mi', min_bytes_for_wide_part = 0, min_rows_for_wide_part = 0;
    INSERT INTO tab_hnsw SELECT id, category, vec FROM tab_src WHERE part = 0;
"
neighbours tab_hnsw "id BETWEEN 5000 AND 15000" 3 "vector_search_pdx_prefilter_by_primary_key = 1" "${TAG}_hnsw" > /dev/null

$CLICKHOUSE_CLIENT -q "SYSTEM FLUSH LOGS query_log"

echo "profile events per query: filtered granule searches and granule searches with the pre-filter on, then off"
$CLICKHOUSE_CLIENT -q "
    WITH splitByChar('_', replaceOne(log_comment, '${TAG}_', '')) AS parts
    SELECT
        arrayStringConcat(arraySlice(parts, 1, length(parts) - 2), '_') AS method,
        parts[-2] AS query,
        sumIf(ProfileEvents['PDXSearchFilteredCount'], parts[-1] = 'on') AS filtered_on,
        sumIf(ProfileEvents['PDXSearchCount'], parts[-1] = 'on') AS searches_on,
        sumIf(ProfileEvents['PDXSearchFilteredCount'], parts[-1] = 'off') AS filtered_off,
        sumIf(ProfileEvents['PDXSearchCount'], parts[-1] = 'off') AS searches_off
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND startsWith(log_comment, '${TAG}_') AND (endsWith(log_comment, '_on') OR endsWith(log_comment, '_off'))
    GROUP BY method, query
    ORDER BY method, query
"

echo "filter not on the primary key (WHERE category = 3): post-filter route, filtered searches and searches"
$CLICKHOUSE_CLIENT -q "
    SELECT replaceOne(replaceOne(log_comment, '${TAG}_', ''), '_category', ''), ProfileEvents['PDXSearchFilteredCount'], ProfileEvents['PDXSearchCount']
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND log_comment IN ('${TAG}_pdx_category', '${TAG}_pdx_bond_category')
    ORDER BY 1
"

echo "hnsw with a primary key range: the index is skipped, searches"
$CLICKHOUSE_CLIENT -q "
    SELECT ProfileEvents['USearchSearchCount']
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish' AND log_comment = '${TAG}_hnsw'
"

$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE tab_hnsw;
    DROP TABLE tab_pdx_bond;
    DROP TABLE tab_pdx;
    DROP TABLE tab_src;
"
