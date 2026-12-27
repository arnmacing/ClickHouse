-- Tags: no-fasttest, no-ordinary-database, use-pdx

-- The squared length of large and small Float32 vectors does not fit into Float32.

SET allow_experimental_pdx_vector_similarity_index = 1;
SET vector_search_pdx_n_probe = 1000000;

DROP TABLE IF EXISTS tab;

SELECT 'pdx, cosineDistance, 1e18';
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'cosineDistance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab SELECT number, [toFloat32(1e18 * cos(number / 1000)), toFloat32(1e18 * sin(number / 1000))] FROM numbers(3000);
SELECT arraySort(groupArray(id)) FROM (SELECT id FROM tab ORDER BY cosineDistance(vec, [cos(1.5001), sin(1.5001)]) LIMIT 3);
DROP TABLE tab;

SELECT 'pdx, cosineDistance, 1e-30';
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'cosineDistance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab SELECT number, [toFloat32(1e-30 * cos(number / 1000)), toFloat32(1e-30 * sin(number / 1000))] FROM numbers(3000);
SELECT arraySort(groupArray(id)) FROM (SELECT id FROM tab ORDER BY cosineDistance(vec, [cos(1.5001), sin(1.5001)]) LIMIT 3);
DROP TABLE tab;

SELECT 'pdx, cosineDistance, 1e-41';
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'cosineDistance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab SELECT number, [toFloat32(1e-41 * cos(number / 1000)), toFloat32(1e-41 * sin(number / 1000))] FROM numbers(3000);
SELECT arraySort(groupArray(id)) FROM (SELECT id FROM tab ORDER BY cosineDistance(vec, [cos(1.5001), sin(1.5001)]) LIMIT 3);
DROP TABLE tab;

CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx', 'L2Distance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab VALUES (1, [1e30, 1.]); -- { serverError INCORRECT_DATA }
INSERT INTO tab VALUES (1, [1., 1.]);
SELECT id FROM tab ORDER BY L2Distance(vec, [1e30, 1.]) LIMIT 1; -- { serverError BAD_ARGUMENTS }
DROP TABLE tab;

SELECT 'pdx_bond, cosineDistance, 1e18';
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'cosineDistance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab SELECT number, [toFloat32(1e18 * cos(number / 1000)), toFloat32(1e18 * sin(number / 1000))] FROM numbers(3000);
SELECT arraySort(groupArray(id)) FROM (SELECT id FROM tab ORDER BY cosineDistance(vec, [cos(1.5001), sin(1.5001)]) LIMIT 3);
DROP TABLE tab;

SELECT 'pdx_bond, cosineDistance, 1e-30';
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'cosineDistance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab SELECT number, [toFloat32(1e-30 * cos(number / 1000)), toFloat32(1e-30 * sin(number / 1000))] FROM numbers(3000);
SELECT arraySort(groupArray(id)) FROM (SELECT id FROM tab ORDER BY cosineDistance(vec, [cos(1.5001), sin(1.5001)]) LIMIT 3);
DROP TABLE tab;

SELECT 'pdx_bond, cosineDistance, 1e-41';
CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'cosineDistance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab SELECT number, [toFloat32(1e-41 * cos(number / 1000)), toFloat32(1e-41 * sin(number / 1000))] FROM numbers(3000);
SELECT arraySort(groupArray(id)) FROM (SELECT id FROM tab ORDER BY cosineDistance(vec, [cos(1.5001), sin(1.5001)]) LIMIT 3);
DROP TABLE tab;

CREATE TABLE tab (id UInt32, vec Array(Float32), INDEX idx vec TYPE vector_similarity('pdx_bond', 'L2Distance', 2)) ENGINE = MergeTree ORDER BY id;
INSERT INTO tab VALUES (1, [1e30, 1.]); -- { serverError INCORRECT_DATA }
INSERT INTO tab VALUES (1, [1., 1.]);
SELECT id FROM tab ORDER BY L2Distance(vec, [1e30, 1.]) LIMIT 1; -- { serverError BAD_ARGUMENTS }
DROP TABLE tab;
