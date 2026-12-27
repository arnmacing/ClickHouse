-- Tags: no-fasttest, no-ordinary-database, use-pdx

-- The distances are not exactly 0, because the rotation of the vectors has rounding errors.
-- Empty mesoclusters in the hierarchical k-means of the `pdx` method (used for granules with many vectors) led to out of bounds accesses.

SET allow_experimental_pdx_vector_similarity_index = 1;
SET max_block_size = 1000000, min_insert_block_size_rows = 1000000, min_insert_block_size_bytes = 0, max_insert_threads = 1;

DROP TABLE IF EXISTS tab;
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 32) GRANULARITY 100)
ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 8192, index_granularity_bytes = '10Mi';

SELECT 'all vectors are identical';
INSERT INTO tab SELECT number, arrayWithConstant(32, 1.) FROM numbers(131072);
SELECT count(), max(distance) < 0.001 FROM (SELECT L2Distance(vec, arrayWithConstant(32, 1.)) AS distance FROM tab ORDER BY distance LIMIT 10);

SELECT 'three distinct vectors';
TRUNCATE TABLE tab;
INSERT INTO tab SELECT number, arrayWithConstant(32, number % 3) FROM numbers(131072);
SELECT count(), max(distance) < 0.001 FROM (SELECT L2Distance(vec, arrayWithConstant(32, 2.)) AS distance FROM tab ORDER BY distance LIMIT 10 SETTINGS vector_search_pdx_n_probe = 1000000);

DROP TABLE tab;
