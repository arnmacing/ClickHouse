#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>
#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>
#include <Common/Allocator.h>
#include <Common/Exception.h>
#include <IO/ReadBuffer.h>
#include <IO/ReadHelpers.h>
#include <IO/WriteBuffer.h>
#include <IO/WriteHelpers.h>

#include <pdx/indexes/flat.hpp>
#include <pdx/indexes/ivf_tree.hpp>
#include <pdx/indexes/ivf_vanilla.hpp>
#include <pdx/ivf_searcher.hpp>
#include <pdx/pruners/adsampling.hpp>

#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <utility>

/// The kernels of the build (`PdxKernelVariant::Auto`), on the library in its own namespace. This unit also owns the
/// build of the granules and the query preparation. See `PdxIndexWrapperImpl.inc` for the shared search path.
#define PDX_NS PDX
#define PDX_WRAPPER_KERNEL_VARIANT PdxKernelVariant::Auto
#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapperImpl.inc>

namespace DB
{

namespace
{

/// Granules with fewer vectors get a flat index (one cluster, no k-means), the others an IVF index with about
/// 256 vectors per cluster.
constexpr size_t PDX_FLAT_INDEX_MAX_ROWS = 2048;
constexpr UInt32 PDX_ROWS_PER_CLUSTER = 256;
constexpr UInt32 PDX_MIN_CLUSTERS = 8;
constexpr UInt32 PDX_MAX_CLUSTERS = 4096;
constexpr UInt32 PDX_KMEANS_ITERATIONS = 8;

std::shared_ptr<PDX::ADSamplingPruner> getKernelPruner(const PdxIndexParams &, const PdxPrunerCache::PrunerPtr & shared_pruner)
{
    return shared_pruner;
}

PDX::DistanceMetric toCwidaMetric(PdxMetricKind metric_kind)
{
    switch (metric_kind)
    {
        case PdxMetricKind::L2SQ:
            return PDX::DistanceMetric::L2SQ;
        case PdxMetricKind::COSINE:
            return PDX::DistanceMetric::COSINE;
    }
    std::unreachable();
}

PDX::PDXIndexConfig makeCwidaConfig(const PdxIndexParams & params, PdxIndexKind kind, size_t rows)
{
    PDX::PDXIndexConfig config;
    config.num_dimensions = params.dimensions;
    config.distance_metric = toCwidaMetric(params.metric_kind);
    config.seed = params.rotation_seed;
    config.kmeans_iters = PDX_KMEANS_ITERATIONS;
    config.hierarchical_indexing = true;
    if (kind == PdxIndexKind::IVF)
    {
        const UInt64 clusters = (rows + PDX_ROWS_PER_CLUSTER - 1) / PDX_ROWS_PER_CLUSTER;
        config.num_clusters = static_cast<UInt32>(std::clamp<UInt64>(clusters, PDX_MIN_CLUSTERS, PDX_MAX_CLUSTERS));
    }
    config.is_data_transformed = false;
    config.expect_appends = false;
    config.centroid_quantization = PDX::CentroidQuantization::F32;
    /// nullptr: the library creates its default executor, which is the serial one under the ClickHouse build flags.
    config.executor = nullptr;
    config.allocator = &getPdxMemoryAllocator();
    return config;
}

PdxGranuleIndexPtr buildCwidaGranuleIndex(const PdxIndexParams & params, std::vector<float> && embeddings, size_t rows)
{
    checkParams(params);
    if (rows == 0 || embeddings.size() != rows * params.dimensions)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot build a pdx granule index from {} values for {} rows of {} dimensions",
            embeddings.size(), rows, params.dimensions);
    if (rows > std::numeric_limits<uint32_t>::max())
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports at most {} vectors per granule, got {}", std::numeric_limits<uint32_t>::max(), rows);

    const PdxIndexKind kind = rows < PDX_FLAT_INDEX_MAX_ROWS ? PdxIndexKind::Flat : PdxIndexKind::IVF;
    PdxPrunerCache::PrunerPtr pruner = getSharedPruner(params);
    const PDX::PDXIndexConfig config = makeCwidaConfig(params, kind, rows);

    std::unique_ptr<PDX::IPDXIndex> index = pdxCall(ErrorCodes::BAD_ARGUMENTS, "BuildIndex", [&]
    {
        std::unique_ptr<PDX::IPDXIndex> result;
        if (kind == PdxIndexKind::Flat)
            result = std::make_unique<PDX::FlatIndex>(config, *pruner);
        else
            result = std::make_unique<PDX::PDXIndexF32>(config, *pruner);
        result->BuildIndex(embeddings.data(), rows);
        return result;
    });

    /// The index holds its own (normalized, rotated) copy of the vectors.
    embeddings = {};

    return std::make_shared<PdxCwidaGranuleIndex>(params, kind, rows, pruner, pruner, std::move(index));
}

PdxPreparedQuery prepareCwidaQuery(const PdxIndexParams & params, const std::vector<float> & raw)
{
    checkParams(params);
    if (raw.size() != params.dimensions)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The reference vector has {} dimensions, the index {}", raw.size(), params.dimensions);

    /// Same transformation as the library applies to the indexed vectors: normalize for the cosine metric, then rotate.
    std::vector<float> normalized = raw;
    if (params.metric_kind == PdxMetricKind::COSINE)
    {
        double norm_squared = 0.0;
        for (float value : normalized)
            norm_squared += static_cast<double>(value) * static_cast<double>(value);
        if (norm_squared > 0.0)
        {
            const auto inverse_norm = static_cast<float>(1.0 / std::sqrt(norm_squared));
            for (float & value : normalized)
                value *= inverse_norm;
        }
    }

    PdxPreparedQuery query{.method = VectorSimilarityMethod::PDX, .metric_kind = params.metric_kind, .data = std::vector<float>(params.dimensions)};
    PdxPrunerCache::PrunerPtr pruner = getSharedPruner(params);
    pdxCall(ErrorCodes::LOGICAL_ERROR, "PreprocessQuery", [&] { pruner->PreprocessQuery(normalized.data(), query.data.data()); });
    return query;
}

}

PdxGranuleIndexPtr buildPdxGranuleIndex(VectorSimilarityMethod method, const PdxIndexParams & params, std::vector<float> && embeddings, size_t rows)
{
    switch (method)
    {
        case VectorSimilarityMethod::PDX:
            return buildCwidaGranuleIndex(params, std::move(embeddings), rows);
        case VectorSimilarityMethod::PDX_BOND:
            return buildPdxBondGranuleIndex(params, std::move(embeddings), rows);
        case VectorSimilarityMethod::HNSW:
            break;
    }
    throw Exception(ErrorCodes::LOGICAL_ERROR, "Vector similarity method {} is not a PDX method", static_cast<UInt64>(method));
}

PdxGranuleIndexPtr loadPdxGranuleIndex(VectorSimilarityMethod method, const PdxIndexParams & params, ReadBuffer & in, PdxKernelVariant kernels)
{
    switch (method)
    {
        case VectorSimilarityMethod::PDX:
            switch (kernels)
            {
                case PdxKernelVariant::Auto:
                    return loadCwidaGranuleIndexImpl(params, in);
                case PdxKernelVariant::Scalar:
                    return loadCwidaGranuleIndexScalar(params, in);
            }
            throw Exception(ErrorCodes::LOGICAL_ERROR, "Unknown pdx kernel variant {}", static_cast<UInt64>(kernels));
        case VectorSimilarityMethod::PDX_BOND:
            return loadPdxBondGranuleIndex(params, in);
        case VectorSimilarityMethod::HNSW:
            break;
    }
    throw Exception(ErrorCodes::LOGICAL_ERROR, "Vector similarity method {} is not a PDX method", static_cast<UInt64>(method));
}

PdxPreparedQuery preparePdxQuery(VectorSimilarityMethod method, const PdxIndexParams & params, const std::vector<float> & raw)
{
    switch (method)
    {
        case VectorSimilarityMethod::PDX:
            return prepareCwidaQuery(params, raw);
        case VectorSimilarityMethod::PDX_BOND:
            return preparePdxBondQuery(params, raw);
        case VectorSimilarityMethod::HNSW:
            break;
    }
    throw Exception(ErrorCodes::LOGICAL_ERROR, "Vector similarity method {} is not a PDX method", static_cast<UInt64>(method));
}

}

#endif
