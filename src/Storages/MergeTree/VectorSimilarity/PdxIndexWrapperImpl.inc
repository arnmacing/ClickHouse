/// The search path of the `pdx` method on cwida/PDX: the granule index class and its loader. Not a header: it is included
/// by exactly two translation units that instantiate it on two instances of the library, see `PdxKernelVariant`:
///
/// - `PdxIndexWrapper.cpp`: namespace `PDX`, the kernels of the build (`-ffp-contract=fast`); it also holds the build of
///   the granules and the query preparation, which exist once;
/// - `PdxIndexWrapperScalar.cpp`: the same headers renamed into namespace `PDX_scalar` (`#define PDX PDX_scalar` around
///   the library includes), with the SIMD computers shadowed by the scalar ones and the auto-vectorizers off.
///
/// The renaming is ODR-safe: every entity of the library gets another mangled name in the scalar unit, so no definition
/// is shared with the first unit (the bare token `PDX` occurs in the headers only as `namespace PDX`, `PDX::` and inside
/// string literals). Eigen, NumKong and SuperKMeans are included before the renaming and keep their names; they are
/// compiled for the same ISA in both units, so the one copy of their inline functions the linker keeps is valid either
/// way. Everything below lives in an anonymous namespace of the including unit.
///
/// The including unit defines before this file:
/// - `PDX_NS`: the namespace of its library instance (`PDX` or `PDX_scalar`);
/// - `PDX_WRAPPER_KERNEL_VARIANT`: the `PdxKernelVariant` it implements;
/// and after it the function `getKernelPruner` declared below.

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

static_assert(PDX_MAX_DIMENSIONS == PDX_NS::PDX_MAX_DIMS);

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

void checkParams(const PdxIndexParams & params)
{
    if (params.dimensions == 0 || params.dimensions > PDX_MAX_DIMENSIONS)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports dimensions from 1 up to {}, got {}", PDX_MAX_DIMENSIONS, params.dimensions);
    if (params.rotation_kind != PdxRotationKind::DenseSeeded)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "Unsupported rotation kind {} of the pdx index", static_cast<UInt64>(params.rotation_kind));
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

/// Allocator of the large buffers of the library (clusters, centroids, row id mappings). It routes them through
/// `Allocator<false>`, so the memory is accounted in `CurrentMemoryTracker` of the thread that builds or loads the
/// index. Zero-byte requests bypass `Allocator`, which does not expect them. One instance per library instance, as the
/// interface class belongs to the namespace of the library (`PDXIndexConfig::allocator` must outlive the indexes).
class PdxMemoryAllocator final : public PDX_NS::MemoryAllocator
{
public:
    void * Allocate(size_t bytes) override
    {
        if (bytes == 0)
            return ::operator new[](0);
        return allocator.alloc(bytes);
    }

    void Free(void * ptr, size_t bytes) override
    {
        if (bytes == 0)
        {
            ::operator delete[](ptr);
            return;
        }
        allocator.free(ptr, bytes);
    }

private:
    Allocator<false> allocator;
};

PDX_NS::MemoryAllocator & getPdxMemoryAllocator()
{
    static PdxMemoryAllocator instance;
    return instance;
}

/// The one pruner per (dimensions, seed, kind) that holds the ADSampling rotation matrix, shared by all granules and
/// queries of the process through `PdxPrunerCache`. Its type belongs to namespace `PDX`, the one of the first unit.
PdxPrunerCache::PrunerPtr getSharedPruner(const PdxIndexParams & params)
{
    return PdxPrunerCache::instance().getOrCreate({.dimensions = params.dimensions, .seed = params.rotation_seed, .kind = params.rotation_kind});
}

/// The pruner of this library instance for the shared pruner of `params`, defined by the including unit: the shared
/// pruner itself in the unit of namespace `PDX`, a pruner of namespace `PDX_scalar` holding a copy of its rotation
/// matrix in the scalar unit (a `reinterpret_cast` between the two class types would be undefined behaviour even though
/// they come from the same header text).
std::shared_ptr<PDX_NS::ADSamplingPruner> getKernelPruner(const PdxIndexParams & params, const PdxPrunerCache::PrunerPtr & shared_pruner);

class PdxCwidaGranuleIndex final : public IPdxGranuleIndex
{
public:
    PdxCwidaGranuleIndex(
        const PdxIndexParams & params_,
        PdxIndexKind kind_,
        size_t num_vectors_,
        PdxPrunerCache::PrunerPtr shared_pruner_,
        std::shared_ptr<PDX_NS::ADSamplingPruner> pruner_,
        std::unique_ptr<skmeans::ParallelExecutor> executor_,
        std::unique_ptr<PDX_NS::IPDXIndex> index_)
        : params(params_)
        , kind(kind_)
        , num_vectors(num_vectors_)
        , shared_pruner(std::move(shared_pruner_))
        , pruner(std::move(pruner_))
        , executor(std::move(executor_))
        , index(std::move(index_))
    {
    }

    [[nodiscard]] VectorSimilarityMethod method() const override { return VectorSimilarityMethod::PDX; }
    [[nodiscard]] UInt32 dimensions() const override { return params.dimensions; }
    [[nodiscard]] size_t numVectors() const override { return num_vectors; }
    [[nodiscard]] PdxKernelVariant kernelVariant() const override { return PDX_WRAPPER_KERNEL_VARIANT; }

    [[nodiscard]] size_t memoryUsageBytes() const override
    {
        /// The pruners are shared and accounted by the metric `VectorSimilarityIndexPdxPrunerCacheBytes`.
        return sizeof(*this) + index->GetInMemorySizeInBytes();
    }

    void serialize(WriteBuffer & out) override
    {
        writeIntBinary(static_cast<UInt8>(params.metric_kind), out);
        writeIntBinary(static_cast<UInt8>(params.rotation_kind), out);
        writeIntBinary(params.rotation_seed, out);
        writeIntBinary(params.n_probe_default, out);
        writeIntBinary(static_cast<UInt64>(num_vectors), out);
        for (float value : PdxPrunerCache::fingerprint(*shared_pruner))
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

        std::vector<PDX_NS::KNNCandidate> candidates;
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
            PDX_NS::TopKHeap heap(/*thread_safe=*/false);
            std::unique_ptr<PDX_NS::IIterativeSearch> cursor = index->BeginIterativeSearch(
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
            candidates = PDX_NS::BuildResultSetFromHeap(k, heap.heap);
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
    /// The pruner of `PdxPrunerCache` (the fingerprint of the rotation is taken from it) and the pruner of this library
    /// instance, referenced by `index`, so it must outlive it (members are destroyed in reverse order). The same object
    /// in the unit of namespace `PDX`.
    const PdxPrunerCache::PrunerPtr shared_pruner;
    const std::shared_ptr<PDX_NS::ADSamplingPruner> pruner;
    /// The executor the index was built with (`PdxThreadPoolExecutor`, only in granules built by this process), which
    /// the index also asks for when it is saved, so it is destroyed after the index. nullptr in loaded granules: the
    /// library owns a serial one then.
    const std::unique_ptr<skmeans::ParallelExecutor> executor;
    const std::unique_ptr<PDX_NS::IPDXIndex> index;
};

PdxGranuleIndexPtr loadCwidaGranuleIndexImpl(const PdxIndexParams & params, ReadBuffer & in)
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

    PdxPrunerCache::PrunerPtr shared_pruner = getSharedPruner(params);

    /// A different compiler, library version or floating point contraction produces another rotation matrix, and such
    /// a granule must not be searched with the regenerated one.
    if (!PdxPrunerCache::fingerprintMatches(*shared_pruner, persisted_fingerprint))
        throw Exception(ErrorCodes::INCORRECT_DATA,
            "Vector similarity index granule was built by an incompatible build (rotation fingerprint mismatch: stored [{}], regenerated [{}]). Please drop the index and create it again.",
            fmt::join(persisted_fingerprint, ", "), fmt::join(PdxPrunerCache::fingerprint(*shared_pruner), ", "));

    std::shared_ptr<PDX_NS::ADSamplingPruner> pruner = getKernelPruner(params, shared_pruner);

    std::unique_ptr<PDX_NS::IPDXIndex> index;
    {
        ReadBufferStreamBuf streambuf(in);
        std::istream stream(&streambuf);
        stream.exceptions(std::ios::badbit);
        index = pdxCall(ErrorCodes::INCORRECT_DATA, "LoadPDXIndexFromStream", [&]
        {
            return PDX_NS::LoadPDXIndexFromStream(stream, *pruner, /*cluster_source=*/nullptr, &getPdxMemoryAllocator());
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

    return std::make_shared<PdxCwidaGranuleIndex>(
        params, static_cast<PdxIndexKind>(kind_raw), num_vectors, std::move(shared_pruner), std::move(pruner), /*executor=*/nullptr, std::move(index));
}

}

}
