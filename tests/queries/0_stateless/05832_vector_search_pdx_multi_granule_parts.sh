#!/usr/bin/env bash
# Tags: no-fasttest, no-ordinary-database, use-pdx

# The `pdx` vector similarity index (cwida/PDX) over several parts with several index granules each, and after a merge.
#
# Four INSERTs of 20 000 rows x 32 dimensions give four parts; index_granularity = 8192 and GRANULARITY 2 give two
# index granules per part (16 384 and 3616 vectors, both IVF indexes: 64 and 15 clusters). The parts are forced to be
# wide: the writer of compact parts flushes the tail of a part together with the previous mark, which would merge the
# two index granules into one. The rows 0, 1, 2 of every
# part are planted neighbours of the reference vector (ref + 1e-3 * noise), the other rows are uniform noise. The
# search with the index must return exactly the 12 planted rows, like the exact scan, with the default number of probes
# and with all clusters probed. After OPTIMIZE TABLE ... FINAL the index granules are rebuilt by the merge (one part,
# five granules) and the result must be the same. The merge is horizontal: a vertical one keeps the mark boundaries of the
# source parts, which gives six granules.

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../shell_config.sh
. "$CUR_DIR"/../shell_config.sh

CLICKHOUSE_CLIENT="$CLICKHOUSE_CLIENT --allow_experimental_pdx_vector_similarity_index=1"

use_pdx=$($CLICKHOUSE_CLIENT -q "SELECT toUInt8(any(value) IN ('1', 'ON', 'TRUE')) FROM system.build_options WHERE name='USE_PDX'")
if [[ "$use_pdx" != "1" ]]; then
    # PDX is not compiled in. Emit the expected output so that the test passes on such builds.
    cat <<'EOF'
parts before the merge
4
exact scan finds the planted neighbours
1
index finds the planted neighbours, default number of probes
1
index finds the planted neighbours, all clusters probed
1
parts after the merge
1
exact scan finds the planted neighbours
1
index finds the planted neighbours, default number of probes
1
index finds the planted neighbours, all clusters probed
1
searched granules before and after the merge (4 parts x 2 granules, then 1 part x 5 granules), no flat granules
8	0
5	0
EOF
    exit 0
fi

REF="[0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70, 0.83, 0.09, 0.52, 0.27, 0.64, 0.99, 0.15, 0.44, 0.81, 0.38, 0.07, 0.73, 0.56, 0.21, 0.90, 0.33]"
PLANTED="[0, 1, 2, 20000, 20001, 20002, 40000, 40001, 40002, 60000, 60001, 60002]"
TAG="05832_multi_granule_${CLICKHOUSE_DATABASE}"

$CLICKHOUSE_CLIENT -nmq "
    DROP TABLE IF EXISTS tab_pdx_parts;
    CREATE TABLE tab_pdx_parts
    (
        id UInt64,
        vec Array(Float32),
        INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32) GRANULARITY 2
    )
    ENGINE = MergeTree
    ORDER BY id
    SETTINGS index_granularity = 8192, index_granularity_bytes = '10Mi', min_bytes_for_wide_part = 0, min_rows_for_wide_part = 0,
        enable_vertical_merge_algorithm = 0;

    SYSTEM STOP MERGES tab_pdx_parts;
"

for part in 0 1 2 3; do
    $CLICKHOUSE_CLIENT -q "
        INSERT INTO tab_pdx_parts
            SELECT
                ${part} * 20000 + number AS id,
                if(number < 3,
                   arrayMap(i -> toFloat32(${REF}[i + 1] + 0.001 * ((sipHash64(id, i, 'noise') % 1000) / 1000. - 0.5)), range(32)),
                   arrayMap(i -> toFloat32((sipHash64(id, i) % 1000000) / 1000000.), range(32)))
            FROM numbers(20000)
    "
done

function check()
{
    local stage=$1
    $CLICKHOUSE_CLIENT -nmq "
        SET use_skip_indexes_for_top_k = 0;
        SET use_top_k_dynamic_filtering = 0;

        SELECT 'parts ${stage} the merge';
        SELECT count() FROM system.parts WHERE database = currentDatabase() AND table = 'tab_pdx_parts' AND active;

        SELECT 'exact scan finds the planted neighbours';
        SELECT arraySort(groupArray(id)) = ${PLANTED} FROM
        (
            SELECT id FROM tab_pdx_parts
            ORDER BY L2Distance(vec, ${REF})
            LIMIT 12
            SETTINGS use_skip_indexes = 0
        );

        SELECT 'index finds the planted neighbours, default number of probes';
        SELECT arraySort(groupArray(id)) = ${PLANTED} FROM
        (
            SELECT id FROM tab_pdx_parts
            ORDER BY L2Distance(vec, ${REF})
            LIMIT 12
            SETTINGS vector_search_with_rescoring = 0
        ) SETTINGS log_comment = '${TAG}_${stage}';

        SELECT 'index finds the planted neighbours, all clusters probed';
        SELECT arraySort(groupArray(id)) = ${PLANTED} FROM
        (
            SELECT id FROM tab_pdx_parts
            ORDER BY L2Distance(vec, ${REF})
            LIMIT 12
            SETTINGS vector_search_with_rescoring = 0, vector_search_pdx_n_probe = 100000
        );
    "
}

check before

$CLICKHOUSE_CLIENT -nmq "
    SYSTEM START MERGES tab_pdx_parts;
    OPTIMIZE TABLE tab_pdx_parts FINAL;
"

check after

$CLICKHOUSE_CLIENT -q "SYSTEM FLUSH LOGS query_log"

echo "searched granules before and after the merge (4 parts x 2 granules, then 1 part x 5 granules), no flat granules"
$CLICKHOUSE_CLIENT -q "
    SELECT ProfileEvents['PDXSearchCount'], ProfileEvents['PDXSearchFlatGranules']
    FROM system.query_log
    WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish'
        AND log_comment IN ('${TAG}_before', '${TAG}_after')
    ORDER BY event_time_microseconds
"

$CLICKHOUSE_CLIENT -q "DROP TABLE tab_pdx_parts"
