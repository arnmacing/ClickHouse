#include "config.h"

#if USE_PDX

#include <gtest/gtest.h>

#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#include <Common/Exception.h>
#include <IO/ReadBufferFromString.h>
#include <IO/WriteBufferFromString.h>

#include <pcg_random.hpp>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace
{

using namespace DB;

constexpr UInt32 DIMENSIONS = 8;

/// Offsets in the payload of an IVF granule of the `pdx` method.
constexpr size_t LIBRARY_STREAM = 83;
constexpr size_t NUM_CLUSTERS = LIBRARY_STREAM + 2 + 45 + 12;
constexpr size_t CLUSTER_TABLE = NUM_CLUSTERS + 4 + 1;

struct TestGranule
{
    VectorSimilarityMethod method;
    PdxIndexParams params;
    size_t rows;
    std::string payload;
};

TestGranule makeGranule(VectorSimilarityMethod method, size_t rows)
{
    TestGranule granule{.method = method, .params = {.dimensions = DIMENSIONS}, .rows = rows, .payload = {}};
    pcg64_fast generator(rows);
    VectorWithMemoryTracking<float> vectors(rows * DIMENSIONS);
    for (float & value : vectors)
        value = static_cast<float>(generator() % 1000);

    WriteBufferFromOwnString out;
    buildPdxGranuleIndex(method, granule.params, std::move(vectors), rows)->serialize(out);
    granule.payload = out.str();
    return granule;
}

/// Returns whether the payload was accepted. A search in an accepted granule must return valid rows.
bool loadAndSearch(const TestGranule & granule, const std::string & payload)
{
    PdxGranuleIndexPtr index;
    try
    {
        ReadBufferFromString in(payload);
        index = loadPdxGranuleIndex(granule.method, granule.params, in);
    }
    catch (const Exception &)
    {
        return false;
    }

    const PdxPreparedQuery query = preparePdxQuery(granule.method, granule.params, std::vector<float>(DIMENSIONS, 500.0f));
    std::vector<size_t> passing_rows;
    for (size_t row = 0; row < granule.rows; row += 3)
        passing_rows.push_back(row);
    const std::vector<size_t> * filters[] = {nullptr, &passing_rows};
    for (const auto * filter : filters)
    {
        PdxSearchStats stats;
        const auto result = index->search({.query = query, .k = 10, .n_probe = 1000000, .passing_row_ids = filter}, stats);
        EXPECT_LE(result.rows.size(), 10u);
        for (const auto row : result.rows)
            EXPECT_LT(row, granule.rows);
    }
    return true;
}

template <typename T>
std::string patched(std::string payload, size_t offset, T value)
{
    std::memcpy(payload.data() + offset, &value, sizeof(value));
    return payload;
}

}

TEST(PdxGranule, CorruptedIVFGranuleIsRejected)
{
    const auto granule = makeGranule(VectorSimilarityMethod::PDX, 4096);
    ASSERT_TRUE(loadAndSearch(granule, granule.payload));

    UInt32 num_clusters = 0;
    std::memcpy(&num_clusters, granule.payload.data() + NUM_CLUSTERS, sizeof(num_clusters));
    ASSERT_EQ(num_clusters, 16u);
    const size_t centroids = CLUSTER_TABLE + num_clusters * 16 + 1;
    const size_t row_ids = centroids + num_clusters * DIMENSIONS * sizeof(float);

    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, NUM_CLUSTERS, UInt32(-1))));
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, CLUSTER_TABLE, UInt32(-1)))) << "vectors of a cluster";
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, CLUSTER_TABLE + 4, UInt32(0)))) << "capacity of a cluster";
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, CLUSTER_TABLE + 8, UInt64(-1)))) << "offset of a cluster";
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, centroids, std::numeric_limits<float>::quiet_NaN())));
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, row_ids, UInt64(1) << 60))) << "number of row ids";
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, row_ids + 8, UInt32(1'000'000)))) << "cluster of a row id";
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, row_ids + 12, UInt32(1'000'000)))) << "position of a row id";
    EXPECT_FALSE(loadAndSearch(granule, patched(granule.payload, row_ids + 8 + 4096 * 8, UInt32(1'000'000)))) << "row id in a cluster";
}

TEST(PdxGranule, RandomCorruptionIsHarmless)
{
    const TestGranule granules[] = {
        makeGranule(VectorSimilarityMethod::PDX, 100),
        makeGranule(VectorSimilarityMethod::PDX, 4096),
        makeGranule(VectorSimilarityMethod::PDX_BOND, 1000)};

    pcg64_fast generator(42);
    for (const auto & granule : granules)
    {
        ASSERT_TRUE(loadAndSearch(granule, granule.payload));
        /// Every byte of the head, where the sizes are, and random bytes of the rest.
        const size_t head = std::min<size_t>(1000, granule.payload.size());
        for (size_t offset = 0; offset < head; ++offset)
            for (const char byte : {'\0', '\x01', '\x7f', '\xff'})
                loadAndSearch(granule, patched(granule.payload, offset, byte));
        for (size_t i = 0; i < 1000; ++i)
            loadAndSearch(granule, patched(granule.payload, generator() % (granule.payload.size() - 4), static_cast<UInt32>(generator())));
        for (size_t size = 0; size < granule.payload.size(); size += 1 + granule.payload.size() / 100)
            EXPECT_FALSE(loadAndSearch(granule, granule.payload.substr(0, size)));
    }
}

TEST(PdxGranule, IdenticalVectors)
{
    const PdxIndexParams params{.dimensions = 32};
    const size_t rows = 131072;
    auto index = buildPdxGranuleIndex(VectorSimilarityMethod::PDX, params, VectorWithMemoryTracking<float>(rows * params.dimensions, 1.0f), rows);
    PdxSearchStats stats;
    const auto query = preparePdxQuery(VectorSimilarityMethod::PDX, params, std::vector<float>(params.dimensions, 1.0f));
    const auto result = index->search({.query = query, .k = 10, .n_probe = 1000000}, stats);
    EXPECT_EQ(result.rows.size(), 10u);
    EXPECT_EQ(stats.vectors_in_probed_clusters, rows);
}

#endif
