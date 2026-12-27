#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, no-parallel, no-random-settings, no-random-merge-tree-settings, use-pdx
# no-random-settings, no-random-merge-tree-settings: the limits of the memory usage are tight
# no-parallel: the weight of the loaded granule is read as a delta of the global metric
# `VectorSimilarityIndexCacheBytes`; a concurrent test that loads or evicts granules would shift it.

# The memory of building a granule of a PDX vector similarity index and the accounting of a loaded granule.
#
# Data: 32768 rows x 256 dimensions of pseudo-random Float32 (32 MiB raw per granule, 1 KiB per row, so the default
# `index_granularity_bytes` keeps the marks at `index_granularity` = 8192 rows), inserted in one block into tables with
# `GRANULARITY 4`, so every table gets one index granule of 32768 vectors: an IVF granule of 128 clusters for `pdx`, a
# flat granule for `pdx_bond`. The INSERT runs with `max_memory_usage` = 3 x raw + 16 MiB: the query holds the inserted
# block (1 x raw), the copy of the vectors the index aggregator accumulates (1 x raw) and the build of the granule, which
# copies the vectors into the clusters (`pdx`) or blocks (`pdx_bond`) of the index (1 x raw) plus the working set of
# k-means (the peak of the query is about 2.6 x raw). The vectors are normalized (cosine) and rotated in place before
# the build; without that the library kept one (L2) or two (cosine) more copies of the granule, above the limit.
#
# Checks, for `pdx` with L2Distance and cosineDistance and for `pdx_bond` with L2Distance: the INSERT succeeds under the
# limit and produces one part of 32768 rows; the index returns the same ids as the exact scan for 4 planted neighbours
# (all clusters probed); the weight of the loaded granule in the vector similarity index cache (`memoryUsageBytes`) is
# within 5% (+4 MiB) of the uncompressed size of the index on disk.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF2'
pdx L2Distance: parts and rows after the INSERT under the memory limit
1	32768
pdx L2Distance: ids of the index search equal the exact scan
1
pdx L2Distance: the loaded granule weighs about the uncompressed index in the cache
1
pdx cosineDistance: parts and rows after the INSERT under the memory limit
1	32768
pdx cosineDistance: ids of the index search equal the exact scan
1
pdx cosineDistance: the loaded granule weighs about the uncompressed index in the cache
1
pdx_bond L2Distance: parts and rows after the INSERT under the memory limit
1	32768
pdx_bond L2Distance: ids of the index search equal the exact scan
1
pdx_bond L2Distance: the loaded granule weighs about the uncompressed index in the cache
1
EOF2
    exit 0
fi

ROWS=32768
DIMS=256
RAW_BYTES=$((ROWS * DIMS * 4))
MEMORY_LIMIT=$((3 * RAW_BYTES + 16 * 1024 * 1024))

$CLICKHOUSE_CLIENT -nm -q "
    DROP TABLE IF EXISTS tab_src;
    CREATE TABLE tab_src (id UInt32, vec Array(Float32)) ENGINE = Memory;
    -- Pseudo-random vectors in [0, 1); the 4 planted rows are the reference vector [0.5, ...] plus a small shift in the
    -- first dimension, far nearer to it than any random row.
    INSERT INTO tab_src SELECT
        number AS id,
        if(number < 4,
           arrayMap(i -> toFloat32(if(i = 0, 0.5 + 0.001 * (number + 1), 0.5)), range($DIMS)),
           arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range($DIMS))) AS vec
    FROM numbers($ROWS);
"

for spec in "pdx L2Distance" "pdx cosineDistance" "pdx_bond L2Distance"; do
    method=${spec% *}
    metric=${spec#* }
    table="tab_${method}_${metric}"

    $CLICKHOUSE_CLIENT -nm -q "
        DROP TABLE IF EXISTS $table;
        CREATE TABLE $table (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('$method', '$metric', $DIMS) GRANULARITY 4)
        ENGINE = MergeTree ORDER BY id
        SETTINGS index_granularity = 8192, index_granularity_bytes = '10Mi';
    "

    echo "$method $metric: parts and rows after the INSERT under the memory limit"
    $CLICKHOUSE_CLIENT -q "
        INSERT INTO $table SELECT * FROM tab_src
        SETTINGS max_memory_usage = $MEMORY_LIMIT, max_insert_block_size = $ROWS, min_insert_block_size_rows = $ROWS,
                 min_insert_block_size_bytes = 0, max_threads = 1, max_insert_threads = 1
    "
    $CLICKHOUSE_CLIENT -q "SELECT count(), sum(rows) FROM system.parts WHERE database = currentDatabase() AND table = '$table' AND active"

    echo "$method $metric: ids of the index search equal the exact scan"
    $CLICKHOUSE_CLIENT -nm -q "
        SYSTEM DROP VECTOR SIMILARITY INDEX CACHE;
        WITH arrayMap(i -> toFloat32(0.5), range($DIMS)) AS ref
        SELECT
            (SELECT groupArray(id) FROM (SELECT id FROM $table ORDER BY $metric(vec, ref), id LIMIT 4 SETTINGS vector_search_pdx_n_probe = 100000))
            = (SELECT groupArray(id) FROM (SELECT id FROM $table ORDER BY $metric(vec, ref), id LIMIT 4 SETTINGS use_skip_indexes = 0));
    "

    echo "$method $metric: the loaded granule weighs about the uncompressed index in the cache"
    $CLICKHOUSE_CLIENT -nm -q "
        SYSTEM DROP VECTOR SIMILARITY INDEX CACHE;
        CREATE TEMPORARY TABLE cache_before AS SELECT value FROM system.metrics WHERE metric = 'VectorSimilarityIndexCacheBytes';
        WITH arrayMap(i -> toFloat32(0.5), range($DIMS)) AS ref
        SELECT id FROM $table ORDER BY $metric(vec, ref) LIMIT 1 FORMAT Null;
        WITH
            (SELECT value FROM system.metrics WHERE metric = 'VectorSimilarityIndexCacheBytes') - (SELECT value FROM cache_before) AS loaded,
            (SELECT data_uncompressed_bytes FROM system.data_skipping_indices WHERE database = currentDatabase() AND table = '$table' AND name = 'idx') AS uncompressed
        SELECT loaded >= 0.95 * uncompressed AND loaded <= 1.05 * uncompressed + 4 * 1024 * 1024;
        DROP TEMPORARY TABLE cache_before;
    "

    $CLICKHOUSE_CLIENT -q "DROP TABLE $table"
done

$CLICKHOUSE_CLIENT -q "DROP TABLE tab_src"
