-- Tags: no-fasttest, no-ordinary-database, use-pdx

-- Two PDX indexes on the same column return the same rows. They must not share a pruning bound, otherwise the rows are counted
-- twice and the bound drops below the distance of the 10th neighbour.

SET allow_experimental_pdx_vector_similarity_index = 1;
SET use_skip_indexes_for_top_k = 0;
SET use_top_k_dynamic_filtering = 0;
SET max_threads_for_indexes = 1;

DROP TABLE IF EXISTS tab;
CREATE TABLE tab
(
    id UInt32,
    vec Array(Float32),
    INDEX idx1 vec TYPE vector_similarity('pdx_bond', 'L2Distance', 2) GRANULARITY 100,
    INDEX idx2 vec TYPE vector_similarity('pdx_bond', 'L2Distance', 2) GRANULARITY 1000
)
ENGINE = MergeTree ORDER BY id SETTINGS index_granularity = 8192, index_granularity_bytes = '10Mi';

SYSTEM STOP MERGES tab;
INSERT INTO tab SELECT number, [number + 1, 0.] FROM numbers(1000);
INSERT INTO tab SELECT 10000 + number, [number + 1.5, 0.] FROM numbers(1000);

SELECT groupArray(distance) FROM (SELECT L2Distance(vec, [0., 0.]) AS distance FROM tab ORDER BY distance LIMIT 10 SETTINGS vector_search_pdx_shared_pruning_bound = 1);
SELECT groupArray(distance) FROM (SELECT L2Distance(vec, [0., 0.]) AS distance FROM tab ORDER BY distance LIMIT 10 SETTINGS vector_search_pdx_shared_pruning_bound = 0);

DROP TABLE tab;
