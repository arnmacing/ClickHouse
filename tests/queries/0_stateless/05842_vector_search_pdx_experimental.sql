-- Tags: no-fasttest, no-ordinary-database, use-pdx

-- The PDX methods of the vector similarity index are experimental.

DROP TABLE IF EXISTS tab;
SET allow_experimental_pdx_vector_similarity_index = 0;

CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 2)) ENGINE = MergeTree ORDER BY id; -- { serverError SUPPORT_IS_DISABLED }
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'L2Distance', 2)) ENGINE = MergeTree ORDER BY id; -- { serverError SUPPORT_IS_DISABLED }

CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx_hnsw vec TYPE vector_similarity('hnsw', 'L2Distance', 2)) ENGINE = MergeTree ORDER BY id;
ALTER TABLE tab ADD INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 2); -- { serverError SUPPORT_IS_DISABLED }
ALTER TABLE tab ADD INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 2) SETTINGS allow_experimental_pdx_vector_similarity_index = 1;

SELECT 'an existing index does not need the setting';
ALTER TABLE tab ADD COLUMN x UInt8;
DETACH TABLE tab SYNC;
ATTACH TABLE tab;
INSERT INTO tab (id, vec) VALUES (1, [1., 1.]), (2, [2., 2.]);
SELECT id FROM tab ORDER BY L2Distance(vec, [2., 2.]) LIMIT 1;

DROP TABLE tab;
