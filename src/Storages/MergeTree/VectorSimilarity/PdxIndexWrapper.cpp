#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>
#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>
#include <Common/Allocator.h>
#include <Common/Exception.h>
#include <Common/getNumberOfCPUCoresToUse.h>
#include <Common/threadPoolCallbackRunner.h>
#include <Core/ServerSettings.h>
#include <Interpreters/Context.h>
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
#include <cstring>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <utility>

/// The kernels of the build (`PdxKernelVariant::Auto`), on the library in its own namespace. This unit also owns the
/// build of the granules and the query preparation. See `PdxIndexWrapperImpl.inc` for the shared search path.
namespace DB
{
/// Also declared by `PdxIndexWrapperImpl.inc`; repeated here for the style check, which looks per file.
namespace ErrorCodes
{
    extern const int BAD_ARGUMENTS;
    extern const int LOGICAL_ERROR;
}
}

#define PDX_NS PDX
#define PDX_WRAPPER_KERNEL_VARIANT PdxKernelVariant::Auto
#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapperImpl.inc>

namespace DB
{

namespace ServerSetting
{
    extern const ServerSettingsUInt64 max_build_vector_similarity_index_thread_pool_size;
}

namespace
{

/// Granules with fewer vectors get a flat index (one cluster, no k-means), the others an IVF index with about
/// 256 vectors per cluster.
constexpr size_t PDX_FLAT_INDEX_MAX_ROWS = 2048;
constexpr UInt32 PDX_ROWS_PER_CLUSTER = 256;
constexpr UInt32 PDX_MIN_CLUSTERS = 8;
constexpr UInt32 PDX_MAX_CLUSTERS = 4096;
constexpr UInt32 PDX_KMEANS_ITERATIONS = 8;
/// Rows per block of the in-place preprocessing of the vectors before the build (see `preprocessEmbeddingsInPlace`).
constexpr size_t PDX_PREPROCESS_BLOCK_ROWS = 2048;

std::shared_ptr<PDX::ADSamplingPruner> getKernelPruner(const PdxIndexParams &, const PdxPrunerCache::PrunerPtr & shared_pruner)
{
    return shared_pruner;
}

/// `skmeans::ParallelExecutor` of the build over the global thread pool that builds vector similarity indexes (server
/// setting `max_build_vector_similarity_index_thread_pool_size`), shared with the HNSW builds so that simultaneous
/// builds do not oversubscribe the machine. The library splits every parallel loop into at most `NumWorkers` ranges and
/// calls `fn` once per range; `ParallelFor` runs them as tasks of the pool and returns only when all of them finished
/// (or rethrows the first error after all of them finished), so the lambdas of the library may reference the stack of
/// the caller. The tasks join the thread group of the caller, so their memory is accounted to the build. The library
/// never nests `ParallelFor`.
class PdxThreadPoolExecutor final : public skmeans::ParallelExecutor
{
public:
    PdxThreadPoolExecutor(ThreadPool & pool_, size_t workers_)
        : pool(pool_)
        , workers(workers_)
    {
    }

    size_t NumWorkers() const override { return workers; }

    void ParallelFor(size_t n, const std::function<void(size_t, size_t, size_t)> & fn) override
    {
        if (n == 0)
            return;
        const size_t threads = std::min(workers, n);
        if (threads == 1)
        {
            fn(0, n, 0);
            return;
        }
        /// The runner waits for every scheduled task in its destructor as well, so `fn` (a parameter, destroyed after
        /// the runner) is never used by a task that outlives this call, even when a later scheduling throws.
        ThreadPoolCallbackRunnerLocal<void> runner(pool, ThreadName::MERGETREE_VECTOR_SIM_INDEX);
        for (size_t worker = 0; worker < threads; ++worker)
            runner.enqueueAndKeepTrack([&fn, n, threads, worker] { fn(n * worker / threads, n * (worker + 1) / threads, worker); });
        runner.waitForAllToFinishAndRethrowFirstError();
    }

private:
    ThreadPool & pool;
    const size_t workers;
};

/// The executor of a build: the pool executor above when the server has a global context and the pool has more than
/// one thread, else nullptr, which makes the library use its default (serial under the ClickHouse build flags).
std::unique_ptr<skmeans::ParallelExecutor> makeBuildExecutor()
{
    ContextPtr context = Context::getGlobalContextInstance();
    if (!context)
        return nullptr;
    size_t workers = context->getServerSettings()[ServerSetting::max_build_vector_similarity_index_thread_pool_size];
    if (workers == 0)
        workers = getNumberOfCPUCoresToUse();
    if (workers <= 1)
        return nullptr;
    return std::make_unique<PdxThreadPoolExecutor>(context->getBuildVectorSimilarityIndexThreadPool(), workers);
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

PDX::PDXIndexConfig makeCwidaConfig(const PdxIndexParams & params, PdxIndexKind kind, size_t rows, skmeans::ParallelExecutor * executor)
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
    /// The vectors are normalized and rotated in place before the build (`preprocessEmbeddingsInPlace`), so the
    /// library does not allocate a transformed copy of the whole granule next to the raw one.
    config.is_data_transformed = true;
    /// Built clusters get one free slot instead of the capacity for appends; the granules are never appended to.
    config.expect_appends = false;
    config.centroid_quantization = PDX::CentroidQuantization::F32;
    /// nullptr: the library creates its default executor, which is the serial one under the ClickHouse build flags.
    /// The executor must outlive the index: the library asks for it again when saving.
    config.executor = executor;
    config.allocator = &getPdxMemoryAllocator();
    return config;
}

/// The transformation the library applies to the indexed vectors (`IVFUtils::NormalizeAndRotate`): normalization to the
/// unit sphere for the cosine metric, then the ADSampling rotation. Done here in place, block by block through a
/// scratch buffer of `PDX_PREPROCESS_BLOCK_ROWS` rows (the rotation is a GEMM and cannot run in place), so that the
/// build keeps one copy of the raw granule instead of two (three for the cosine metric, where the library normalizes
/// into a second buffer before rotating into a third). The library then copies the vectors into its clusters, which
/// bounds the peak of the build by about twice the raw granule plus the k-means working set.
void preprocessEmbeddingsInPlace(
    const PdxIndexParams & params, const PDX::ADSamplingPruner & pruner, skmeans::ParallelExecutor * executor, std::vector<float> & embeddings, size_t rows)
{
    const size_t dimensions = params.dimensions;

    if (params.metric_kind == PdxMetricKind::COSINE)
    {
        for (size_t row = 0; row < rows; ++row)
        {
            float * vector = embeddings.data() + row * dimensions;
            double norm_squared = 0.0;
            for (size_t i = 0; i < dimensions; ++i)
                norm_squared += static_cast<double>(vector[i]) * static_cast<double>(vector[i]);
            /// A zero vector stays zero, as in the library.
            if (norm_squared == 0.0)
                continue;
            const auto inverse_norm = static_cast<float>(1.0 / std::sqrt(norm_squared));
            for (size_t i = 0; i < dimensions; ++i)
                vector[i] *= inverse_norm;
        }
    }

    const size_t block_rows = std::min(rows, PDX_PREPROCESS_BLOCK_ROWS);
    std::vector<float> scratch(block_rows * dimensions);
    pdxCall(ErrorCodes::LOGICAL_ERROR, "PreprocessEmbeddings", [&]
    {
        for (size_t begin = 0; begin < rows; begin += block_rows)
        {
            const size_t count = std::min(block_rows, rows - begin);
            float * block = embeddings.data() + begin * dimensions;
            /// The pruner of the cache is unbound (serial); the rotation of a block is split between the workers of the
            /// executor of the build when there is one.
            pruner.PreprocessEmbeddings(block, scratch.data(), count, executor);
            std::memcpy(block, scratch.data(), count * dimensions * sizeof(float));
        }
    });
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
    std::unique_ptr<skmeans::ParallelExecutor> executor = makeBuildExecutor();
    const PDX::PDXIndexConfig config = makeCwidaConfig(params, kind, rows, executor.get());

    /// The raw vectors become the transformed ones (`config.is_data_transformed`).
    preprocessEmbeddingsInPlace(params, *pruner, executor.get(), embeddings, rows);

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

    /// The index holds its own copy of the vectors (the clusters): release the transformed input before the granule
    /// is created, and the capacity with it.
    std::vector<float>().swap(embeddings);

    return std::make_shared<PdxCwidaGranuleIndex>(params, kind, rows, pruner, pruner, std::move(executor), std::move(index));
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
