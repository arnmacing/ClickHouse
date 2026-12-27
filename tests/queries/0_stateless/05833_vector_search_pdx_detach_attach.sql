-- Tags: no-fasttest, no-ordinary-database, no-parallel, use-pdx
-- no-parallel: drops the vector similarity index cache

-- Tests that the granules of the PDX vector similarity indexes (methods `pdx` and `pdx_bond`) survive DETACH/ATTACH of
-- the table and a cleared vector similarity index cache, i.e. that they are read back from disk correctly. Both kinds
-- of `pdx` granules are covered: an IVF granule (4096 vectors, 16 clusters) and a flat one (1000 vectors, below the
-- 2048-vector threshold). The rows 0, 1, 2 are planted neighbours of the reference vector, the other rows are noise.

SET allow_experimental_pdx_vector_similarity_index = 1;
SET use_skip_indexes_for_top_k = 0;
SET use_top_k_dynamic_filtering = 0;
SET vector_search_with_rescoring = 0;

DROP TABLE IF EXISTS tab_pdx_ivf;
DROP TABLE IF EXISTS tab_pdx_flat;
DROP TABLE IF EXISTS tab_bond_large;
DROP TABLE IF EXISTS tab_bond_small;

CREATE TABLE tab_pdx_ivf (id UInt64, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 16) GRANULARITY 4) ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';
CREATE TABLE tab_pdx_flat (id UInt64, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 16) GRANULARITY 4) ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';
CREATE TABLE tab_bond_large (id UInt64, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'L2Distance', 16) GRANULARITY 4) ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';
CREATE TABLE tab_bond_small (id UInt64, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'L2Distance', 16) GRANULARITY 4) ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 1024, index_granularity_bytes = '10Mi';

INSERT INTO tab_pdx_ivf SELECT number, if(number < 3, arrayMap(i -> toFloat32([0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70][i + 1] + 0.001 * ((sipHash64(number, i, 'noise') % 1000) / 1000. - 0.5)), range(16)), arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(16))) FROM numbers(4096);
INSERT INTO tab_pdx_flat SELECT number, if(number < 3, arrayMap(i -> toFloat32([0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70][i + 1] + 0.001 * ((sipHash64(number, i, 'noise') % 1000) / 1000. - 0.5)), range(16)), arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(16))) FROM numbers(1000);
INSERT INTO tab_bond_large SELECT number, if(number < 3, arrayMap(i -> toFloat32([0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70][i + 1] + 0.001 * ((sipHash64(number, i, 'noise') % 1000) / 1000. - 0.5)), range(16)), arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(16))) FROM numbers(4096);
INSERT INTO tab_bond_small SELECT number, if(number < 3, arrayMap(i -> toFloat32([0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70][i + 1] + 0.001 * ((sipHash64(number, i, 'noise') % 1000) / 1000. - 0.5)), range(16)), arrayMap(i -> toFloat32((sipHash64(number, i) % 1000000) / 1000000.), range(16))) FROM numbers(1000);

SELECT 'pdx, IVF granule';
SELECT id FROM (SELECT id FROM tab_pdx_ivf ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_pdx_ivf_before';
DETACH TABLE tab_pdx_ivf SYNC;
ATTACH TABLE tab_pdx_ivf;
SYSTEM DROP VECTOR SIMILARITY INDEX CACHE;
SELECT id FROM (SELECT id FROM tab_pdx_ivf ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_pdx_ivf_after';

SELECT 'pdx, flat granule';
SELECT id FROM (SELECT id FROM tab_pdx_flat ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_pdx_flat_before';
DETACH TABLE tab_pdx_flat SYNC;
ATTACH TABLE tab_pdx_flat;
SYSTEM DROP VECTOR SIMILARITY INDEX CACHE;
SELECT id FROM (SELECT id FROM tab_pdx_flat ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_pdx_flat_after';

SELECT 'pdx_bond, 4096 vectors';
SELECT id FROM (SELECT id FROM tab_bond_large ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_bond_large_before';
DETACH TABLE tab_bond_large SYNC;
ATTACH TABLE tab_bond_large;
SYSTEM DROP VECTOR SIMILARITY INDEX CACHE;
SELECT id FROM (SELECT id FROM tab_bond_large ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_bond_large_after';

SELECT 'pdx_bond, 1000 vectors';
SELECT id FROM (SELECT id FROM tab_bond_small ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_bond_small_before';
DETACH TABLE tab_bond_small SYNC;
ATTACH TABLE tab_bond_small;
SYSTEM DROP VECTOR SIMILARITY INDEX CACHE;
SELECT id FROM (SELECT id FROM tab_bond_small ORDER BY L2Distance(vec, [0.12, 0.93, 0.47, 0.05, 0.66, 0.31, 0.88, 0.24, 0.59, 0.77, 0.02, 0.41, 0.95, 0.18, 0.36, 0.70]) LIMIT 3) ORDER BY id SETTINGS log_comment = '05833_case_bond_small_after';

-- Every search went through the index (one granule per table), the granule was loaded from disk each time (cache miss),
-- the IVF granule of `pdx` reports its 16 clusters and the other three granules are flat.
SELECT 'searches, cache misses, IVF clusters total, flat granules';
SYSTEM FLUSH LOGS query_log;
SELECT
    replaceOne(log_comment, '05833_case_', ''),
    ProfileEvents['PDXSearchCount'],
    ProfileEvents['VectorSimilarityIndexCacheMisses'],
    ProfileEvents['PDXSearchClustersTotal'],
    ProfileEvents['PDXSearchFlatGranules']
FROM system.query_log
WHERE event_date >= yesterday() AND current_database = currentDatabase() AND type = 'QueryFinish' AND log_comment LIKE '05833\_case\_%'
ORDER BY event_time_microseconds;

DROP TABLE tab_pdx_ivf;
DROP TABLE tab_pdx_flat;
DROP TABLE tab_bond_large;
DROP TABLE tab_bond_small;
