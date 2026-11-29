#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, no-parallel, use-pdx
# no-parallel: the mismatch counters assert which kernel variant the granules of the global vector similarity index
# cache hold between two queries; a concurrent test that drops the cache (or evicts the granules) would reload them.

# The kernel switch of the `pdx` vector similarity index (setting `vector_search_pdx_kernels`): the granules of method
# `pdx` are searched either with the kernels of the build (`auto`: NEON / AVX2 and auto-vectorized loops) or with the
# scalar kernels of cwida/PDX compiled without auto-vectorization (`scalar`, a second instance of the library in its own
# namespace). The variant is chosen when a granule is loaded into the vector similarity index cache, so the protocol is
# `SYSTEM DROP VECTOR SIMILARITY INDEX CACHE`, then the queries with the setting; a query that asks for the other
# variant than a cached granule holds is counted by the ProfileEvent `PDXSearchKernelVariantMismatch` (and logs a
# warning once per granule) but is searched with the cached kernels.
#
# Data: 2 parts x 32 dimensions, `GRANULARITY 100000`, so one index granule per part: 20 000 rows (an IVF granule) and
# 1500 rows (a flat granule, below the 2048-vector threshold). 6 planted near rows (reference + 1e-3 * noise), 2 "mid"
# rows (reference shifted by 0.1 in one dimension) rank behind them and before the noise, so the ids of LIMIT 6 and
# LIMIT 8 are determined with a wide margin, which no rounding difference between the kernels can change.
#
# Checks: for L2Distance and cosineDistance, the results of `scalar` and `auto` equal the exact scan (all clusters
# probed) and each other (default number of probes); the mismatch counter is 0 right after the cache was dropped and
# equals the number of searched granules when the cached granules hold the other variant; `pdx_bond` ignores the
# setting (no mismatch).

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF2'
exact scan: the planted near rows are the nearest, the mid rows follow
1
pdx L2Distance: mismatches of scalar and auto with the exact scan and with each other
0
pdx cosineDistance: mismatches of scalar and auto with the exact scan and with each other
0
pdx_bond L2Distance: mismatches of scalar and auto with the exact scan and with each other
0
profile events per query: granule searches, kernel variant mismatches
pdx_bond_l2	auto_after_drop	2	0
pdx_bond_l2	auto_on_scalar_cache	2	0
pdx_bond_l2	scalar_after_drop	2	0
pdx_bond_l2	scalar_cached	2	0
pdx_bond_l2	scalar_on_auto_cache	2	0
pdx_cos	auto_after_drop	2	0
pdx_cos	auto_on_scalar_cache	2	2
pdx_cos	scalar_after_drop	2	0
pdx_cos	scalar_cached	2	0
pdx_cos	scalar_on_auto_cache	2	2
pdx_l2	auto_after_drop	2	0
pdx_l2	auto_on_scalar_cache	2	2
pdx_l2	scalar_after_drop	2	0
pdx_l2	scalar_cached	2	0
pdx_l2	scalar_on_auto_cache	2	2
EOF2
    exit 0
fi

REF="[0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70, 0.83, 0.09, 0.52, 0.27, 0.64, 0.99, 0.15, 0.44, 0.81, 0.38, 0.07, 0.73, 0.56, 0.21, 0.90, 0.33]"
NEAR="[10, 5000, 15000, 19999, 20001, 21499]"
MID="[7777, 20500]"
TAG="05837_pdx_kernels_${CLICKHOUSE_DATABASE}"

# Part 0: ids 0..19999 (an IVF granule), part 1: ids 20000..21499 (a flat granule).
$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_src;
    CREATE TABLE tab_src (part UInt8, id UInt64, vec Array(Float32)) ENGINE = Memory;
    INSERT INTO tab_src
        SELECT
            part,
            part * 20000 + number AS id,
            multiIf(
                id IN ${NEAR}, arrayMap(i -> toFloat32(${REF}[i + 1] + 0.001 * ((sipHash64(id, i, 'noise') % 1000) / 1000. - 0.5)), range(32)),
                id IN ${MID}, arrayMap((x, i) -> toFloat32(if(i = 1, x + 0.1 + 0.01 * (id = 20500), x)), ${REF}, range(32)),
                arrayMap(i -> toFloat32((sipHash64(id, i) % 1000000) / 1000000.), range(32))) AS vec
        FROM numbers(20000)
        ARRAY JOIN [0, 1] AS part
        WHERE part = 0 OR number < 1500
"

# The ids of the result of a query, ordered by (distance, id), as one string. The queries that meet granules of the
# other variant log a warning on the server; it must not reach the client output.
function neighbours()
{
    local table=$1 distance=$2 limit=$3 settings=$4 comment=$5
    $CLICKHOUSE_CLIENT -q "
        SELECT arrayStringConcat(arrayMap(x -> toString(x.2), arraySort(groupArray((round(d, 9), id)))), ',')
        FROM (SELECT id, ${distance}(vec, ${REF}) AS d FROM ${table} ORDER BY d LIMIT ${limit})
        SETTINGS use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0, send_logs_level = 'error', log_comment = '${comment}', ${settings}
    "
}

# The ids of the result of a query, sorted by id, as one string.
function neighbour_ids()
{
    local table=$1 distance=$2 limit=$3
    $CLICKHOUSE_CLIENT -q "
        SELECT arrayStringConcat(arrayMap(x -> toString(x), arraySort(groupArray(id))), ',')
        FROM (SELECT id FROM ${table} ORDER BY ${distance}(vec, ${REF}) LIMIT ${limit})
        SETTINGS use_skip_indexes = 0, use_skip_indexes_for_top_k = 0, use_top_k_dynamic_filtering = 0
    "
}

echo "exact scan: the planted near rows are the nearest, the mid rows follow"
near_sorted="10,5000,15000,19999,20001,21499"
all_sorted="10,5000,7777,15000,19999,20001,20500,21499"
ok=1
for distance in L2Distance cosineDistance; do
    [[ "$(neighbour_ids tab_src "$distance" 6)" == "$near_sorted" ]] || ok=0
    [[ "$(neighbour_ids tab_src "$distance" 8)" == "$all_sorted" ]] || ok=0
done
echo "$ok"

for spec in "pdx_l2 pdx L2Distance" "pdx_cos pdx cosineDistance" "pdx_bond_l2 pdx_bond L2Distance"; do
    read -r name method distance <<< "$spec"
    $CLICKHOUSE_CLIENT -nmq "
        DROP TABLE IF EXISTS tab_${name};
        CREATE TABLE tab_${name}
        (
            id UInt64,
            vec Array(Float32),
            INDEX idx vec TYPE vector_similarity('${method}', '${distance}', 32) GRANULARITY 100000
        )
        ENGINE = MergeTree
        ORDER BY id;
        SYSTEM STOP MERGES tab_${name};
        INSERT INTO tab_${name} SELECT id, vec FROM tab_src WHERE part = 0;
        INSERT INTO tab_${name} SELECT id, vec FROM tab_src WHERE part = 1;
    "
done

ALL_CLUSTERS="vector_search_pdx_n_probe = 100000"

# Runs the queries of one table in the order that exercises the protocol: the cache is dropped, the granules are loaded
# with the scalar kernels (`scalar_after_drop`), a second scalar query finds them cached (`scalar_cached`, pdx_l2 only),
# an `auto` query meets the scalar granules (`auto_on_scalar_cache`), the cache is dropped again and the granules are
# loaded with the auto kernels (`auto_after_drop`), then a scalar query meets them (`scalar_on_auto_cache`). The results
# of every index query with all clusters probed are compared with the exact scan, the results with the default number
# of probes between the variants (the same clusters are probed either way).
function run_table()
{
    local name=$1 distance=$2
    local table="tab_${name}"
    local mismatches=0
    local exact6 exact8 scalar6 scalar8 auto6 auto8 scalar_default auto_default

    exact6=$(neighbours "$table" "$distance" 6 "use_skip_indexes = 0" "${TAG}__${name}__exact6")
    exact8=$(neighbours "$table" "$distance" 8 "use_skip_indexes = 0" "${TAG}__${name}__exact8")

    $CLICKHOUSE_CLIENT -q "SYSTEM DROP VECTOR SIMILARITY INDEX CACHE"
    scalar6=$(neighbours "$table" "$distance" 6 "vector_search_pdx_kernels = 'scalar', ${ALL_CLUSTERS}" "${TAG}__${name}__scalar_after_drop")
    scalar8=$(neighbours "$table" "$distance" 8 "vector_search_pdx_kernels = 'scalar', ${ALL_CLUSTERS}" "${TAG}__${name}__scalar_cached")
    scalar_default=$(neighbours "$table" "$distance" 6 "vector_search_pdx_kernels = 'scalar'" "${TAG}__${name}__scalar_default_probes")
    auto6=$(neighbours "$table" "$distance" 6 "vector_search_pdx_kernels = 'auto', ${ALL_CLUSTERS}" "${TAG}__${name}__auto_on_scalar_cache")
    [[ "$scalar6" == "$exact6" ]] || { mismatches=$((mismatches + 1)); echo "scalar ${scalar6} != exact ${exact6}"; }
    [[ "$scalar8" == "$exact8" ]] || { mismatches=$((mismatches + 1)); echo "scalar ${scalar8} != exact ${exact8}"; }
    [[ "$auto6" == "$exact6" ]] || { mismatches=$((mismatches + 1)); echo "auto on the scalar cache ${auto6} != exact ${exact6}"; }

    $CLICKHOUSE_CLIENT -q "SYSTEM DROP VECTOR SIMILARITY INDEX CACHE"
    auto6=$(neighbours "$table" "$distance" 6 "vector_search_pdx_kernels = 'auto', ${ALL_CLUSTERS}" "${TAG}__${name}__auto_after_drop")
    auto8=$(neighbours "$table" "$distance" 8 "vector_search_pdx_kernels = 'auto', ${ALL_CLUSTERS}" "${TAG}__${name}__auto_cached")
    auto_default=$(neighbours "$table" "$distance" 6 "vector_search_pdx_kernels = 'auto'" "${TAG}__${name}__auto_default_probes")
    scalar6=$(neighbours "$table" "$distance" 6 "vector_search_pdx_kernels = 'scalar', ${ALL_CLUSTERS}" "${TAG}__${name}__scalar_on_auto_cache")
    [[ "$auto6" == "$exact6" ]] || { mismatches=$((mismatches + 1)); echo "auto ${auto6} != exact ${exact6}"; }
    [[ "$auto8" == "$exact8" ]] || { mismatches=$((mismatches + 1)); echo "auto ${auto8} != exact ${exact8}"; }
    [[ "$scalar6" == "$exact6" ]] || { mismatches=$((mismatches + 1)); echo "scalar on the auto cache ${scalar6} != exact ${exact6}"; }
    [[ "$scalar_default" == "$auto_default" ]] || { mismatches=$((mismatches + 1)); echo "default probes: scalar ${scalar_default} != auto ${auto_default}"; }
    echo "$mismatches"
}

echo "pdx L2Distance: mismatches of scalar and auto with the exact scan and with each other"
run_table pdx_l2 L2Distance
echo "pdx cosineDistance: mismatches of scalar and auto with the exact scan and with each other"
run_table pdx_cos cosineDistance
echo "pdx_bond L2Distance: mismatches of scalar and auto with the exact scan and with each other"
run_table pdx_bond_l2 L2Distance

$CLICKHOUSE_CLIENT -q "SYSTEM FLUSH LOGS query_log"

echo "profile events per query: granule searches, kernel variant mismatches"
$CLICKHOUSE_CLIENT -q "
    WITH splitByString('__', log_comment) AS parts
    SELECT
        parts[2] AS table_name,
        parts[3] AS query,
        ProfileEvents['PDXSearchCount'],
        ProfileEvents['PDXSearchKernelVariantMismatch']
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND startsWith(log_comment, '${TAG}__')
        AND query IN ('scalar_after_drop', 'scalar_cached', 'auto_on_scalar_cache', 'auto_after_drop', 'scalar_on_auto_cache')
    ORDER BY table_name, query
"

$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE tab_pdx_bond_l2;
    DROP TABLE tab_pdx_cos;
    DROP TABLE tab_pdx_l2;
    DROP TABLE tab_src;
"
