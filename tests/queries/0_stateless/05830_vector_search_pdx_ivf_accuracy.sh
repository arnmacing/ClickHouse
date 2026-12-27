#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# Accuracy of the IVF path of the `pdx` vector similarity index (cwida/PDX).
#
# 20 000 rows x 32 dimensions in one part. index_granularity = 1024 and GRANULARITY 4 give 4096 vectors per index
# granule, above the threshold (2048) below which `pdx` builds a flat index, so every full granule is an IVF index with
# (4096 + 255) / 256 = 16 clusters. Rows 0..9 are planted neighbours of the reference vector (ref + 1e-3 * noise), the
# other rows are uniform noise. The planted rows must be found exactly, both when all clusters are probed and with the
# default number of probes (5% of the clusters, i.e. one). On purely random data the search is approximate (ADSampling
# pruning is probabilistic), so there the requirement is recall@10 >= 0.9 against the exact scan.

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
index finds the planted neighbours, all clusters probed
1
index finds the planted neighbours, default number of probes
1
recall@10 on random data, all clusters probed
1
index used
1
cosineDistance
exact scan finds the planted neighbours
1
index finds the planted neighbours, all clusters probed
1
index finds the planted neighbours, default number of probes
1
recall@10 on random data, all clusters probed
1
index used
1
EOF
    exit 0
fi

# Query vectors: the planted neighbours sit around REF, the recall check uses an unrelated vector RANDOM_QUERY.
REF="[0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70, 0.83, 0.09, 0.52, 0.27, 0.64, 0.99, 0.15, 0.44, 0.81, 0.38, 0.07, 0.73, 0.56, 0.21, 0.90, 0.33]"
RANDOM_QUERY="[0.55, 0.14, 0.78, 0.92, 0.03, 0.67, 0.29, 0.85, 0.41, 0.10, 0.96, 0.58, 0.22, 0.73, 0.37, 0.06, 0.49, 0.88, 0.17, 0.62, 0.31, 0.75, 0.94, 0.08, 0.46, 0.69, 0.26, 0.83, 0.12, 0.57, 0.39, 0.91]"

for distance in L2Distance cosineDistance; do
$CLICKHOUSE_CLIENT -nmq "
    SET use_skip_indexes_for_top_k = 0;
    SET use_top_k_dynamic_filtering = 0;

    SELECT '${distance}';

    DROP TABLE IF EXISTS tab_pdx_ivf;
    CREATE TABLE tab_pdx_ivf
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('pdx', '${distance}', 32) GRANULARITY 4
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';

    INSERT INTO tab_pdx_ivf
        SELECT
            number,
            if(number < 10,
               arrayMap(i -> toFloat32(${REF}[i + 1] + 0.001 * ((sipHash64(number, i, 'noise') % 1000) / 1000. - 0.5)), range(32)),
               arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(32)))
        FROM numbers(20000);

    SELECT 'exact scan finds the planted neighbours';
    SELECT arraySort(groupArray(id)) = range(10) FROM
    (
        SELECT id FROM tab_pdx_ivf
        ORDER BY ${distance}(vec, ${REF})
        LIMIT 10
        SETTINGS use_skip_indexes = 0
    );

    SELECT 'index finds the planted neighbours, all clusters probed';
    SELECT arraySort(groupArray(id)) = range(10) FROM
    (
        SELECT id FROM tab_pdx_ivf
        ORDER BY ${distance}(vec, ${REF})
        LIMIT 10
        SETTINGS vector_search_with_rescoring = 0, vector_search_pdx_n_probe = 100000
    );

    SELECT 'index finds the planted neighbours, default number of probes';
    SELECT arraySort(groupArray(id)) = range(10) FROM
    (
        SELECT id FROM tab_pdx_ivf
        ORDER BY ${distance}(vec, ${REF})
        LIMIT 10
        SETTINGS vector_search_with_rescoring = 0
    );

    SELECT 'recall@10 on random data, all clusters probed';
    SELECT length(arrayIntersect(
    (
        SELECT groupArray(id) FROM
        (
            SELECT id FROM tab_pdx_ivf
            ORDER BY ${distance}(vec, ${RANDOM_QUERY})
            LIMIT 10
            SETTINGS use_skip_indexes = 0
        )
    ),
    (
        SELECT groupArray(id) FROM
        (
            SELECT id FROM tab_pdx_ivf
            ORDER BY ${distance}(vec, ${RANDOM_QUERY})
            LIMIT 10
            SETTINGS vector_search_with_rescoring = 0, vector_search_pdx_n_probe = 100000
        )
    ))) >= 9;

    SELECT 'index used';
    SELECT countMatches(explain_output, 'vector_similarity') >= 1 FROM
    (
        SELECT arrayStringConcat(groupArray(explain), '\n') AS explain_output FROM
        (
            EXPLAIN indexes = 1
            SELECT id FROM tab_pdx_ivf
            ORDER BY ${distance}(vec, ${REF})
            LIMIT 10
        )
    );

    DROP TABLE tab_pdx_ivf;
"
done
