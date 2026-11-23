#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

#include <Storages/MergeTree/VectorSimilarity/PdxMemory.h>
#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>
#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>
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
#include <ostream>
#include <stdexcept>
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

static_assert(PDX_MAX_DIMENSIONS == PDX::PDX_MAX_DIMS);

/// Granules with fewer vectors get a flat index (one cluster, no k-means), the others an IVF index with about
/// 256 vectors per cluster.
constexpr size_t PDX_FLAT_INDEX_MAX_ROWS = 2048;
constexpr UInt32 PDX_ROWS_PER_CLUSTER = 256;
constexpr UInt32 PDX_MIN_CLUSTERS = 8;
constexpr UInt32 PDX_MAX_CLUSTERS = 4096;
constexpr UInt32 PDX_KMEANS_ITERATIONS = 8;
/// Share of the clusters probed when neither the query nor the index definition says how many.
constexpr double PDX_AUTO_N_PROBE_FRACTION = 0.05;

/// Ends the payload of a granule. Detects a desynchronisation between the bytes `SaveToStream` wrote and the bytes
/// `LoadPDXIndexFromStream` consumed from the shared compressed stream of the granules.
constexpr UInt32 PDX_GRANULE_TRAILER_MAGIC = 0x45584450; /// "PDXE"

/// Persisted in the granules.
enum class PdxIndexKind : UInt8
{
    Flat = 0,
    IVF = 1,
};

/// Translates the exceptions of the library (it throws `std::invalid_argument` for invalid parameters and
/// `std::runtime_error` for malformed or unsupported streams) into `DB::Exception`.
template <typename F>
auto pdxCall(int error_code, std::string_view what, F && f)
{
    try
    {
        return f();
    }
    catch (const Exception &)
    {
        throw;
    }
    catch (const std::invalid_argument & e)
    {
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "cwida/PDX {}: {}", what, e.what());
    }
    catch (const std::exception & e)
    {
        throw Exception(error_code, "cwida/PDX {}: {}", what, e.what());
    }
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

void checkParams(const PdxIndexParams & params)
{
    if (params.dimensions == 0 || params.dimensions > PDX_MAX_DIMENSIONS)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports dimensions from 1 up to {}, got {}", PDX_MAX_DIMENSIONS, params.dimensions);
    if (params.rotation_kind != PdxRotationKind::DenseSeeded)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "Unsupported rotation kind {} of the pdx index", static_cast<UInt64>(params.rotation_kind));
}

/// The pruner owns the ADSampling rotation matrix (dimensions x dimensions floats). One pruner per
/// (dimensions, seed, kind) is shared by all granules and queries of the process through `PdxPrunerCache`.
std::shared_ptr<PDX::ADSamplingPruner> getPruner(const PdxIndexParams & params)
{
    return PdxPrunerCache::instance().getOrCreate({.dimensions = params.dimensions, .seed = params.rotation_seed, .kind = params.rotation_kind});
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

/// Resolution order of the number of clusters to probe: the query setting `vector_search_pdx_n_probe` (`requested`),
/// then the fourth argument of the index definition (`n_probe_default`), then the automatic value, ceil(5% of the
/// clusters). A value of at least `clusters_total` probes every cluster. A flat granule has a single cluster, so every
/// value resolves to 1 there.
UInt32 resolveNProbe(UInt32 requested, UInt32 n_probe_default, UInt32 clusters_total)
{
    UInt64 n_probe = requested;
    if (n_probe == 0)
        n_probe = n_probe_default;
    if (n_probe == 0)
        n_probe = static_cast<UInt64>(std::ceil(PDX_AUTO_N_PROBE_FRACTION * clusters_total));
    return static_cast<UInt32>(std::clamp<UInt64>(n_probe, 1, clusters_total));
}

class PdxCwidaGranuleIndex final : public IPdxGranuleIndex
{
public:
    PdxCwidaGranuleIndex(
        const PdxIndexParams & params_,
        PdxIndexKind kind_,
        size_t num_vectors_,
        std::shared_ptr<PDX::ADSamplingPruner> pruner_,
        std::unique_ptr<PDX::IPDXIndex> index_)
        : params(params_)
        , kind(kind_)
        , num_vectors(num_vectors_)
        , pruner(std::move(pruner_))
        , index(std::move(index_))
    {
    }

    [[nodiscard]] VectorSimilarityMethod method() const override { return VectorSimilarityMethod::PDX; }
    [[nodiscard]] UInt32 dimensions() const override { return params.dimensions; }
    [[nodiscard]] size_t numVectors() const override { return num_vectors; }

    [[nodiscard]] size_t memoryUsageBytes() const override
    {
        /// The pruner is shared and accounted by the metric `VectorSimilarityIndexPdxPrunerCacheBytes`.
        return sizeof(*this) + index->GetInMemorySizeInBytes();
    }

    void serialize(WriteBuffer & out) override
    {
        writeIntBinary(static_cast<UInt8>(params.metric_kind), out);
        writeIntBinary(static_cast<UInt8>(params.rotation_kind), out);
        writeIntBinary(params.rotation_seed, out);
        writeIntBinary(params.n_probe_default, out);
        writeIntBinary(static_cast<UInt64>(num_vectors), out);
        for (float value : PdxPrunerCache::fingerprint(*pruner))
            writeFloatBinary(value, out);
        writeIntBinary(static_cast<UInt8>(kind), out);

        {
            WriteBufferStreamBuf streambuf(out);
            std::ostream stream(&streambuf);
            stream.exceptions(std::ios::badbit);
            pdxCall(ErrorCodes::LOGICAL_ERROR, "SaveToStream", [&] { index->SaveToStream(stream); });
        }

        writeIntBinary(PDX_GRANULE_TRAILER_MAGIC, out);
    }

    [[nodiscard]] NearestNeighbours search(const PdxSearchRequest & request, PdxSearchStats & stats) const override
    {
        if (request.query.method != VectorSimilarityMethod::PDX || request.query.data.size() != params.dimensions)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "The query was prepared for another vector similarity index (method {}, {} dimensions)",
                static_cast<UInt64>(request.query.method), request.query.data.size());

        const UInt32 clusters_total = index->GetNumClusters();
        const UInt32 n_probe = resolveNProbe(request.n_probe, params.n_probe_default, clusters_total);
        const auto k = static_cast<uint32_t>(std::min<size_t>(request.k, std::numeric_limits<uint32_t>::max()));
        const float * query = request.query.data.data();

        /// The library searches the cosine metric as squared L2 on the unit sphere: ||q - v||^2 = 2 - 2 (q . v), hence
        /// cosineDistance = 1 - (q . v) = L2^2 / 2. The results are scaled by `scale`, the shared bound (in the units of
        /// the results) by its inverse when it is injected.
        const float scale = params.metric_kind == PdxMetricKind::COSINE ? 0.5f : 1.0f;
        const float bound_scale = 1.0f / scale;

        /// A pre-filtered search must neither consume nor publish the bound, see `PdxSearchRequest::shared_bound`.
        VectorSearchPruningState * shared_bound = request.passing_row_ids ? nullptr : request.shared_bound;
        bool shared_bound_seeded = false;

        /// A pre-filter that keeps no row of the granule: nothing to search.
        if (request.passing_row_ids && request.passing_row_ids->empty())
        {
            stats.flat = kind == PdxIndexKind::Flat;
            stats.clusters_total = clusters_total;
            NearestNeighbours empty;
            empty.distances.emplace();
            return empty;
        }

        std::vector<PDX::KNNCandidate> candidates;
        size_t clusters_probed = 0;
        UInt64 vectors_in_probed_clusters = 0;
        pdxCall(ErrorCodes::LOGICAL_ERROR, "search", [&]
        {
            /// `IPDXIndex::SetNProbe` writes into the index, which is shared between concurrent queries through the
            /// vector similarity index cache, so the number of probes is applied per cursor instead. The cluster order
            /// (all clusters, nearest centroid first) is computed once per granule and query here and handed to the
            /// cursor, which then probes them in this order without ranking again. Both calls are const on the index:
            /// all per-query state lives in `order`, `heap` and the cursor; the only member of the shared index the
            /// search writes is the relaxed atomic access counter of a cluster (`Cluster::n_accessed`).
            const std::vector<uint32_t> order = index->GetClustersAccessOrder(query, /*is_query_transformed=*/true);
            PDX::TopKHeap heap(/*thread_safe=*/false);
            std::unique_ptr<PDX::IIterativeSearch> cursor = index->BeginIterativeSearch(
                query, k, heap, request.passing_row_ids, /*is_query_transformed=*/true, &order);
            /// One cluster per step, so that the shared bound can be injected before each of them. The cursor reads the
            /// pruning threshold from `heap.kth_distance` (+inf while the heap holds fewer than k, then the library
            /// scans the cluster in full as the START phase; finite: ADSampling pruning from the first vector on), and
            /// `PublishKthDistance` overwrites it with the k-th distance of the local heap after every cluster, so the
            /// shared bound is injected again before every `Next`. Taking the minimum keeps the local bound when it is
            /// tighter. Flat granules are scanned exactly by the library, without pruning, so nothing is injected there.
            for (; clusters_probed < n_probe && !cursor->Done(); ++clusters_probed)
            {
                if (shared_bound && kind == PdxIndexKind::IVF)
                {
                    const float external_bound = shared_bound->load() * bound_scale;
                    if (external_bound < heap.kth_distance.load(std::memory_order_relaxed))
                    {
                        heap.kth_distance.store(external_bound, std::memory_order_relaxed);
                        shared_bound_seeded = true;
                    }
                }
                cursor->Next(1);
                vectors_in_probed_clusters += index->GetClusterSize(order[clusters_probed]);
            }
            candidates = PDX::BuildResultSetFromHeap(k, heap.heap);
        });

        NearestNeighbours result;
        result.rows.reserve(candidates.size());
        result.distances.emplace();
        result.distances->reserve(candidates.size());
        for (const auto & candidate : candidates)
        {
            result.rows.push_back(candidate.index);
            result.distances->push_back(candidate.distance * scale);
        }

        stats.flat = kind == PdxIndexKind::Flat;
        stats.clusters_total = clusters_total;
        stats.clusters_probed = clusters_probed;
        stats.vectors_in_probed_clusters = vectors_in_probed_clusters;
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
    const PdxIndexKind kind;
    const size_t num_vectors;
    /// Referenced by `index`, so it must outlive it (members are destroyed in reverse order).
    const std::shared_ptr<PDX::ADSamplingPruner> pruner;
    const std::unique_ptr<PDX::IPDXIndex> index;
};

PdxGranuleIndexPtr buildCwidaGranuleIndex(const PdxIndexParams & params, std::vector<float> && embeddings, size_t rows)
{
    checkParams(params);
    if (rows == 0 || embeddings.size() != rows * params.dimensions)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot build a pdx granule index from {} values for {} rows of {} dimensions",
            embeddings.size(), rows, params.dimensions);
    if (rows > std::numeric_limits<uint32_t>::max())
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports at most {} vectors per granule, got {}", std::numeric_limits<uint32_t>::max(), rows);

    const PdxIndexKind kind = rows < PDX_FLAT_INDEX_MAX_ROWS ? PdxIndexKind::Flat : PdxIndexKind::IVF;
    std::shared_ptr<PDX::ADSamplingPruner> pruner = getPruner(params);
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

    return std::make_shared<PdxCwidaGranuleIndex>(params, kind, rows, std::move(pruner), std::move(index));
}

PdxGranuleIndexPtr loadCwidaGranuleIndex(const PdxIndexParams & params, ReadBuffer & in)
{
    checkParams(params);

    UInt8 metric_raw = 0;
    UInt8 rotation_kind_raw = 0;
    UInt32 rotation_seed = 0;
    UInt32 n_probe_default = 0;
    UInt64 num_vectors = 0;
    PdxRotationFingerprint persisted_fingerprint{};
    UInt8 kind_raw = 0;

    readIntBinary(metric_raw, in);
    readIntBinary(rotation_kind_raw, in);
    readIntBinary(rotation_seed, in);
    readIntBinary(n_probe_default, in);
    readIntBinary(num_vectors, in);
    for (float & value : persisted_fingerprint)
        readFloatBinary(value, in);
    readIntBinary(kind_raw, in);

    if (metric_raw != static_cast<UInt8>(params.metric_kind))
        throw Exception(ErrorCodes::INCORRECT_DATA,
            "Vector similarity index granule was built with metric {} but the index expects metric {}. Please drop the index and create it again.",
            static_cast<UInt64>(metric_raw), static_cast<UInt64>(params.metric_kind));
    if (rotation_kind_raw != static_cast<UInt8>(params.rotation_kind) || rotation_seed != params.rotation_seed)
        throw Exception(ErrorCodes::INCORRECT_DATA,
            "Vector similarity index granule was built with rotation (kind {}, seed {}) but the index expects (kind {}, seed {}). Please drop the index and create it again.",
            static_cast<UInt64>(rotation_kind_raw), rotation_seed, static_cast<UInt64>(params.rotation_kind), params.rotation_seed);
    if (kind_raw > static_cast<UInt8>(PdxIndexKind::IVF))
        throw Exception(ErrorCodes::INCORRECT_DATA, "Unknown pdx index kind {} in a vector similarity index granule", static_cast<UInt64>(kind_raw));
    if (num_vectors == 0 || num_vectors > std::numeric_limits<uint32_t>::max())
        throw Exception(ErrorCodes::INCORRECT_DATA, "Invalid number of vectors {} in a vector similarity index granule", num_vectors);

    std::shared_ptr<PDX::ADSamplingPruner> pruner = getPruner(params);

    /// A different compiler, library version or floating point contraction produces another rotation matrix, and such
    /// a granule must not be searched with the regenerated one.
    if (!PdxPrunerCache::fingerprintMatches(*pruner, persisted_fingerprint))
        throw Exception(ErrorCodes::INCORRECT_DATA,
            "Vector similarity index granule was built by an incompatible build (rotation fingerprint mismatch: stored [{}], regenerated [{}]). Please drop the index and create it again.",
            fmt::join(persisted_fingerprint, ", "), fmt::join(PdxPrunerCache::fingerprint(*pruner), ", "));

    std::unique_ptr<PDX::IPDXIndex> index;
    {
        ReadBufferStreamBuf streambuf(in);
        std::istream stream(&streambuf);
        stream.exceptions(std::ios::badbit);
        index = pdxCall(ErrorCodes::INCORRECT_DATA, "LoadPDXIndexFromStream", [&]
        {
            return PDX::LoadPDXIndexFromStream(stream, *pruner, /*cluster_source=*/nullptr, &getPdxMemoryAllocator());
        });
        streambuf.commit();
    }

    UInt32 trailer = 0;
    readIntBinary(trailer, in);
    if (trailer != PDX_GRANULE_TRAILER_MAGIC)
        throw Exception(ErrorCodes::INCORRECT_DATA,
            "Vector similarity index granule is corrupted: the pdx payload does not end with the expected marker (got {:#x}). Please drop the index and create it again.",
            trailer);

    if (index->GetNumDimensions() != params.dimensions)
        throw Exception(ErrorCodes::INCORRECT_DATA, "Vector similarity index granule has {} dimensions but the index expects {}. Please drop the index and create it again.",
            index->GetNumDimensions(), params.dimensions);

    return std::make_shared<PdxCwidaGranuleIndex>(params, static_cast<PdxIndexKind>(kind_raw), num_vectors, std::move(pruner), std::move(index));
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
    std::shared_ptr<PDX::ADSamplingPruner> pruner = getPruner(params);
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

PdxGranuleIndexPtr loadPdxGranuleIndex(VectorSimilarityMethod method, const PdxIndexParams & params, ReadBuffer & in)
{
    switch (method)
    {
        case VectorSimilarityMethod::PDX:
            return loadCwidaGranuleIndex(params, in);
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
