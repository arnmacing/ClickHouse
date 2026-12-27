#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, no-object-storage, no-shared-merge-tree
# no-object-storage, no-shared-merge-tree: reads the index file from the local disk

# HNSW indexes must stay readable by versions without the PDX methods, i.e. keep the format version 1.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab;
    CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('hnsw', 'L2Distance', 2))
    ENGINE = MergeTree ORDER BY id SETTINGS min_bytes_for_wide_part = 0, min_bytes_for_full_part_storage = 0, packed_skip_index_max_bytes = 0,
        compress_primary_key = 1, ratio_of_defaults_for_sparse_serialization = 1;
    INSERT INTO tab SELECT number, [number, number] FROM numbers(10);
"

part_path=$($CLICKHOUSE_CLIENT -q "SELECT path FROM system.parts WHERE database = currentDatabase() AND table = 'tab' AND active")
$CLICKHOUSE_COMPRESSOR --decompress < "$(ls "${part_path}"*.idx*)" | head -c 8 | od -An -tu8 | tr -d ' \n'; echo

$CLICKHOUSE_CLIENT -q "DROP TABLE tab"
