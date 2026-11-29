#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

#include <Storages/MergeTree/VectorSimilarity/PdxBondIndex.h>
#include <Common/Exception.h>
#include <IO/ReadBuffer.h>
#include <IO/WriteBuffer.h>

#include <cmath>
#include <utility>

namespace DB
{

namespace ErrorCodes
{
    extern const int BAD_ARGUMENTS;
    extern const int INCORRECT_DATA;
    extern const int LOGICAL_ERROR;
}

namespace
{

static_assert(PDX_MAX_DIMENSIONS == PDXBond::PDX_MAX_DIMS);

PDXBond::DistanceMetric toBondMetric(PdxMetricKind metric_kind)
{
    switch (metric_kind)
    {
        case PdxMetricKind::L2SQ:
            return PDXBond::DistanceMetric::L2SQ;
        case PdxMetricKind::COSINE:
            return PDXBond::DistanceMetric::COSINE;
    }
    std::unreachable();
}

PDXBond::PDXIndexConfig makeBondConfig(const PdxIndexParams & params)
{
    if (params.dimensions == 0 || params.dimensions > PDX_MAX_DIMENSIONS)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx_bond index supports dimensions from 1 up to {}, got {}", PDX_MAX_DIMENSIONS, params.dimensions);

    PDXBond::PDXIndexConfig config;
    config.num_dimensions = params.dimensions;
    config.distance_metric = toBondMetric(params.metric_kind);
    return config;
}

/// `IPdxGranuleIndex` over the in-house core. The core normalizes the vectors and the query itself for the cosine metric
/// and returns cosine distances (squared L2 on the unit sphere divided by two), so nothing is rescaled here.
class PdxBondGranuleIndex final : public IPdxGranuleIndex
{
public:
    explicit PdxBondGranuleIndex(const PdxIndexParams & params_)
        : params(params_)
        , index(makeBondConfig(params_))
    {
    }

    [[nodiscard]] VectorSimilarityMethod method() const override { return VectorSimilarityMethod::PDX_BOND; }
    [[nodiscard]] UInt32 dimensions() const override { return params.dimensions; }
    [[nodiscard]] size_t numVectors() const override { return index.getNumVectors(); }
    [[nodiscard]] size_t memoryUsageBytes() const override { return index.getInMemorySizeInBytes(); }
    [[nodiscard]] PdxKernelVariant kernelVariant() const override { return PdxKernelVariant::Auto; }

    void build(const float * embeddings, size_t rows)
    {
        index.buildIndex(embeddings, rows);
    }

    void serialize(WriteBuffer & out) override
    {
        index.serialize([&](const char * data, size_t size) { out.write(data, size); });
    }

    void load(ReadBuffer & in)
    {
        std::string error;
        if (!index.deserialize([&](char * data, size_t size) { in.readStrict(data, size); }, error))
            throw Exception(ErrorCodes::INCORRECT_DATA, "Vector similarity index could not be loaded: {}. Please drop the index and create it again.", error);
    }

    [[nodiscard]] NearestNeighbours search(const PdxSearchRequest & request, PdxSearchStats & stats) const override
    {
        if (request.query.method != VectorSimilarityMethod::PDX_BOND || request.query.data.size() != params.dimensions)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "The query was prepared for another vector similarity index (method {}, {} dimensions)",
                static_cast<UInt64>(request.query.method), request.query.data.size());

        /// A pre-filtered search must neither consume nor publish the bound, see `PdxSearchRequest::shared_bound`.
        VectorSearchPruningState * shared_bound = request.passing_row_ids ? nullptr : request.shared_bound;
        /// The core searches the cosine metric as squared L2 on the unit sphere (cosineDistance = L2^2 / 2), so the
        /// bound in cosine distances is doubled for it.
        const float bound_scale = params.metric_kind == PdxMetricKind::COSINE ? 2.0f : 1.0f;
        const bool shared_bound_seeded = shared_bound && std::isfinite(shared_bound->load());

        PDXBond::SearchStats core_stats;
        std::vector<PDXBond::KNNCandidate> candidates = request.passing_row_ids
            ? index.filteredSearch(request.query.data.data(), request.k, *request.passing_row_ids, &core_stats)
            : index.search(request.query.data.data(), request.k, &core_stats, shared_bound ? &shared_bound->bound : nullptr, bound_scale);

        NearestNeighbours result;
        result.rows.reserve(candidates.size());
        result.distances.emplace();
        result.distances->reserve(candidates.size());
        for (const auto & candidate : candidates)
        {
            result.rows.push_back(candidate.index);
            result.distances->push_back(candidate.distance);
        }

        /// The core is a flat PDX layout over all vectors of the granule: one cluster, `n_probe` does not apply.
        stats.flat = true;
        stats.clusters_total = 1;
        stats.clusters_probed = 1;
        stats.vectors_in_probed_clusters = index.getNumVectors();
        stats.scanned_values = core_stats.scanned_values;
        stats.pruned_vectors = core_stats.pruned_vectors;
        if (shared_bound)
        {
            stats.shared_bound_seeded = shared_bound_seeded;
            if (shared_bound_seeded)
                shared_bound->seeded_granules.fetch_add(1, std::memory_order_relaxed);
            stats.shared_bound_tightened = shared_bound->merge(*result.distances);
        }
        return result;
    }

private:
    const PdxIndexParams params;
    PDXBond::PDXIndexF32 index;
};

}

PdxGranuleIndexPtr buildPdxBondGranuleIndex(const PdxIndexParams & params, std::vector<float> && embeddings, size_t rows)
{
    if (rows == 0 || embeddings.size() != rows * params.dimensions)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot build a pdx_bond granule index from {} values for {} rows of {} dimensions",
            embeddings.size(), rows, params.dimensions);

    auto index = std::make_shared<PdxBondGranuleIndex>(params);
    index->build(embeddings.data(), rows);
    embeddings = {};
    return index;
}

PdxGranuleIndexPtr loadPdxBondGranuleIndex(const PdxIndexParams & params, ReadBuffer & in)
{
    auto index = std::make_shared<PdxBondGranuleIndex>(params);
    index->load(in);
    return index;
}

PdxPreparedQuery preparePdxBondQuery(const PdxIndexParams & params, const std::vector<float> & raw)
{
    if (raw.size() != params.dimensions)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The reference vector has {} dimensions, the index {}", raw.size(), params.dimensions);

    return PdxPreparedQuery{.method = VectorSimilarityMethod::PDX_BOND, .metric_kind = params.metric_kind, .data = raw};
}

}

#endif
