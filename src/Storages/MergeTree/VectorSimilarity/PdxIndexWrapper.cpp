#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

#include <pdx/indexes/flat.hpp>
#include <pdx/indexes/ivf_vanilla.hpp>

namespace DB
{

std::vector<size_t> pdxFlatIndexNearestNeighbours(UInt32 dimensions, const float * vectors, size_t num_vectors, const float * query, size_t k)
{
    /// The pruner owns the ADSampling rotation matrix (`dimensions` x `dimensions`); in the granule-level
    /// integration it is shared between all granules with the same dimensionality and seed.
    PDX::ADSamplingPruner pruner(dimensions, /*seed=*/42);

    PDX::PDXIndexConfig config;
    config.num_dimensions = dimensions;
    config.distance_metric = PDX::DistanceMetric::L2SQ;
    config.expect_appends = false;

    PDX::FlatIndex index(config, pruner);
    index.BuildIndex(vectors, num_vectors);

    std::vector<PDX::KNNCandidate> candidates = index.Search(query, k);
    std::vector<size_t> result;
    result.reserve(candidates.size());
    for (const auto & candidate : candidates)
        result.push_back(candidate.index);
    return result;
}

}

#endif
