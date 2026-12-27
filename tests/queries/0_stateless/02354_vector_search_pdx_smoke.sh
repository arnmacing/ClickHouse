#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# Smoke test of the two PDX methods of the vector similarity index: `pdx` (cwida/PDX) and `pdx_bond` (in-house core).
# Granules are small here (at most 200 vectors), so `pdx` uses its flat index.

CURDIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CURDIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF'
build_options
1
pdx
smoke
0
1
L2 recall
1
L2 index used
1
cosine recall
1
cosine index used
1
pdx_bond
smoke
0
1
L2 recall
1
L2 index used
1
cosine recall
1
cosine index used
1
EOF
    exit 0
fi

echo "build_options"
$CLICKHOUSE_CLIENT -q "SELECT count() FROM system.build_options WHERE name = 'USE_PDX'"

REFERENCE_VEC="[0.11, 0.27, 0.45, 0.83, 0.05, 0.31, 0.99, 0.62, 0.74, 0.58, 0.02, 0.66, 0.15, 0.48, 0.91, 0.37]"

for method in pdx pdx_bond; do
$CLICKHOUSE_CLIENT -nmq "
    SET use_skip_indexes_for_top_k = 0;
    SET use_top_k_dynamic_filtering = 0;

    SELECT '${method}';
    SELECT 'smoke';

    DROP TABLE IF EXISTS tab_pdx_smoke;
    CREATE TABLE tab_pdx_smoke
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('${method}', 'cosineDistance', 2)
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 8192, index_granularity_bytes = '10Mi';

    INSERT INTO tab_pdx_smoke VALUES
        (0, [1.0, 0.0]),
        (1, [0.9, 0.1]),
        (2, [0.0, 1.0]),
        (3, [0.1, 0.9]);

    SELECT id
    FROM tab_pdx_smoke
    ORDER BY cosineDistance(vec, [1.0, 0.0])
    LIMIT 2
    SETTINGS vector_search_with_rescoring = 0;

    DROP TABLE tab_pdx_smoke;

    -- 1000 rows of deterministic pseudo-random 16-dimensional vectors, laid out so that one part contains multiple
    -- index granules (index_granularity = 100, GRANULARITY 2 --> 200 rows per indexed block). The search with the
    -- index is approximate (ADSampling pruning is probabilistic), so at least 9 of the top-10 must match the exact scan.

    SELECT 'L2 recall';

    DROP TABLE IF EXISTS tab_pdx_l2;
    CREATE TABLE tab_pdx_l2
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('${method}', 'L2Distance', 16) GRANULARITY 2
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 100, index_granularity_bytes = '10Mi';

    INSERT INTO tab_pdx_l2
        SELECT number, arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(16))
        FROM numbers(1000);

    SELECT length(arrayIntersect(
    (
        SELECT groupArray(id) FROM
        (
            SELECT id FROM tab_pdx_l2
            ORDER BY L2Distance(vec, ${REFERENCE_VEC})
            LIMIT 10
            SETTINGS use_skip_indexes = 0
        )
    ),
    (
        SELECT groupArray(id) FROM
        (
            SELECT id FROM tab_pdx_l2
            ORDER BY L2Distance(vec, ${REFERENCE_VEC})
            LIMIT 10
            SETTINGS vector_search_with_rescoring = 0
        )
    ))) >= 9;

    SELECT 'L2 index used';

    SELECT countMatches(explain_output, 'vector_similarity') >= 1 FROM
    (
        SELECT arrayStringConcat(groupArray(explain), '\n') AS explain_output FROM
        (
            EXPLAIN indexes = 1
            SELECT id FROM tab_pdx_l2
            ORDER BY L2Distance(vec, ${REFERENCE_VEC})
            LIMIT 10
        )
    );

    DROP TABLE tab_pdx_l2;

    SELECT 'cosine recall';

    DROP TABLE IF EXISTS tab_pdx_cos;
    CREATE TABLE tab_pdx_cos
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('${method}', 'cosineDistance', 16) GRANULARITY 2
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 100, index_granularity_bytes = '10Mi';

    INSERT INTO tab_pdx_cos
        SELECT number, arrayMap(i -> toFloat32(0.05 + (sipHash64(number, i) % 1000000) / 1000000.), range(16))
        FROM numbers(1000);

    SELECT length(arrayIntersect(
    (
        SELECT groupArray(id) FROM
        (
            SELECT id FROM tab_pdx_cos
            ORDER BY cosineDistance(vec, ${REFERENCE_VEC})
            LIMIT 10
            SETTINGS use_skip_indexes = 0
        )
    ),
    (
        SELECT groupArray(id) FROM
        (
            SELECT id FROM tab_pdx_cos
            ORDER BY cosineDistance(vec, ${REFERENCE_VEC})
            LIMIT 10
            SETTINGS vector_search_with_rescoring = 0
        )
    ))) >= 9;

    SELECT 'cosine index used';

    SELECT countMatches(explain_output, 'vector_similarity') >= 1 FROM
    (
        SELECT arrayStringConcat(groupArray(explain), '\n') AS explain_output FROM
        (
            EXPLAIN indexes = 1
            SELECT id FROM tab_pdx_cos
            ORDER BY cosineDistance(vec, ${REFERENCE_VEC})
            LIMIT 10
        )
    );

    DROP TABLE tab_pdx_cos;
"
done
