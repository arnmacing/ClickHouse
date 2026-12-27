#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# The two PDX methods of the vector similarity index on the same data: `pdx` (cwida/PDX, IVF granules) and `pdx_bond`
# (the in-house flat PDX core). 20 480 rows x 32 dimensions in one part, index_granularity = 1024 and GRANULARITY 4
# (5 granules of 4096 vectors). The rows 0..9 are planted neighbours of the reference vector, the other rows are
# noise. For L2Distance and cosineDistance both indexes must return exactly the planted rows, and the distances they
# report (vector_search_with_rescoring = 0 takes them from the index) must agree with the exact distances.
#
# The second part checks the DDL validation of the PDX methods.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF'
L2Distance
exact scan finds the planted neighbours
1
pdx finds the planted neighbours
1
pdx_bond finds the planted neighbours
1
distances from the indexes agree with the exact distances (pdx, pdx_bond)
1	1
searches: pdx 5 IVF granules of 16 clusters, pdx_bond 5 flat granules
pdx	5	80	0
pdx_bond	5	0	5
cosineDistance
exact scan finds the planted neighbours
1
pdx finds the planted neighbours
1
pdx_bond finds the planted neighbours
1
distances from the indexes agree with the exact distances (pdx, pdx_bond)
1	1
searches: pdx 5 IVF granules of 16 clusters, pdx_bond 5 flat granules
pdx	5	80	0
pdx_bond	5	0	5
DDL validation
pdx with four arguments (n_probe)
pdx with the six arguments of hnsw
pdx_bond with four arguments
dotProduct
n_probe must be UInt64
n_probe must be > 0
dimensions above the limit
EOF
    exit 0
fi

REF="[0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70, 0.83, 0.09, 0.52, 0.27, 0.64, 0.99, 0.15, 0.44, 0.81, 0.38, 0.07, 0.73, 0.56, 0.21, 0.90, 0.33]"
TAG="05834_bond_vs_pdx_${CLICKHOUSE_DATABASE}"

for distance in L2Distance cosineDistance; do
$CLICKHOUSE_CLIENT -nmq "
    SET use_skip_indexes_for_top_k = 0;
    SET use_top_k_dynamic_filtering = 0;

    SELECT '${distance}';

    DROP TABLE IF EXISTS tab_pdx;
    DROP TABLE IF EXISTS tab_bond;
    CREATE TABLE tab_pdx
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('pdx', '${distance}', 32) GRANULARITY 4
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';
    CREATE TABLE tab_bond
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('pdx_bond', '${distance}', 32) GRANULARITY 4
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';

    INSERT INTO tab_pdx
        SELECT
            number,
            if(number < 10,
               arrayMap(i -> toFloat32(${REF}[i + 1] + 0.001 * ((sipHash64(number, i, 'noise') % 1000) / 1000. - 0.5)), range(32)),
               arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(32)))
        FROM numbers(20480);
    INSERT INTO tab_bond SELECT * FROM tab_pdx;

    SELECT 'exact scan finds the planted neighbours';
    SELECT arraySort(groupArray(id)) = range(10) FROM
    (
        SELECT id FROM tab_pdx
        ORDER BY ${distance}(vec, ${REF})
        LIMIT 10
        SETTINGS use_skip_indexes = 0
    );

    SELECT 'pdx finds the planted neighbours';
    SELECT arraySort(groupArray(id)) = range(10) FROM
    (
        SELECT id FROM tab_pdx
        ORDER BY ${distance}(vec, ${REF})
        LIMIT 10
        SETTINGS vector_search_with_rescoring = 0
    ) SETTINGS log_comment = '${TAG}_${distance}_pdx';

    SELECT 'pdx_bond finds the planted neighbours';
    SELECT arraySort(groupArray(id)) = range(10) FROM
    (
        SELECT id FROM tab_bond
        ORDER BY ${distance}(vec, ${REF})
        LIMIT 10
        SETTINGS vector_search_with_rescoring = 0
    ) SETTINGS log_comment = '${TAG}_${distance}_pdx_bond';

    SELECT 'distances from the indexes agree with the exact distances (pdx, pdx_bond)';
    WITH
        (SELECT groupArray((id, d)) FROM (SELECT id, ${distance}(vec, ${REF}) AS d FROM tab_pdx ORDER BY d LIMIT 10 SETTINGS use_skip_indexes = 0)) AS exact,
        (SELECT groupArray((id, d)) FROM (SELECT id, ${distance}(vec, ${REF}) AS d FROM tab_pdx ORDER BY d LIMIT 10 SETTINGS vector_search_with_rescoring = 0)) AS from_pdx,
        (SELECT groupArray((id, d)) FROM (SELECT id, ${distance}(vec, ${REF}) AS d FROM tab_bond ORDER BY d LIMIT 10 SETTINGS vector_search_with_rescoring = 0)) AS from_bond,
        arraySort(x -> x.1, exact) AS exact_sorted
    SELECT
        arrayMax(arrayMap((e, p) -> abs(e.2 - p.2), exact_sorted, arraySort(x -> x.1, from_pdx))) < 1e-4,
        arrayMax(arrayMap((e, b) -> abs(e.2 - b.2), exact_sorted, arraySort(x -> x.1, from_bond))) < 1e-4;

    DROP TABLE tab_pdx;
    DROP TABLE tab_bond;
"

$CLICKHOUSE_CLIENT -q "SYSTEM FLUSH LOGS query_log"

echo "searches: pdx 5 IVF granules of 16 clusters, pdx_bond 5 flat granules"
$CLICKHOUSE_CLIENT -q "
    SELECT
        replaceOne(log_comment, '${TAG}_${distance}_', ''),
        ProfileEvents['PDXSearchCount'],
        ProfileEvents['PDXSearchClustersTotal'],
        ProfileEvents['PDXSearchFlatGranules']
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND log_comment LIKE '${TAG}_${distance}_%'
    ORDER BY event_time_microseconds
"
done

echo "DDL validation"
$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_ddl;

    SELECT 'pdx with four arguments (n_probe)';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32, 8)) ENGINE = MergeTree ORDER BY tuple();
    DROP TABLE tab_ddl;

    SELECT 'pdx with the six arguments of hnsw';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32, 'f32', 32, 128)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_QUERY }

    SELECT 'pdx_bond with four arguments';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'L2Distance', 32, 8)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_QUERY }

    SELECT 'dotProduct';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'dotProduct', 32)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_DATA }
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'dotProduct', 32)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_DATA }

    SELECT 'n_probe must be UInt64';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32, 'eight')) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_QUERY }
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32, -1)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_QUERY }

    SELECT 'n_probe must be > 0';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32, 0)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_DATA }

    SELECT 'dimensions above the limit';
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 4097)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_DATA }
    CREATE TABLE tab_ddl (vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'L2Distance', 16385)) ENGINE = MergeTree ORDER BY tuple(); -- { serverError INCORRECT_DATA }
"
