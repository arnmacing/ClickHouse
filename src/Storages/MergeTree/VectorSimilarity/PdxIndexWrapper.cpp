#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>
#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>
#include <Storages/MergeTree/VectorSimilarity/PdxVectorNorm.h>
#include <Common/Allocator.h>
#include <Common/CurrentThread.h>
#include <Common/Exception.h>
#include <Common/getNumberOfCPUCoresToUse.h>
#include <Common/threadPoolCallbackRunner.h>
#include <base/unaligned.h>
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
#include <new>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace DB
{

namespace ErrorCodes
{
    extern const int BAD_ARGUMENTS;
    extern const int INCORRECT_DATA;
    extern const int LOGICAL_ERROR;
}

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

static_assert(PDX_MAX_DIMENSIONS == PDX::PDX_MAX_DIMS);
static_assert(PDX_MAX_ROTATION_DIMENSIONS <= PDX_MAX_DIMENSIONS);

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
    catch (const std::bad_alloc &)
    {
        throw;
    }
    catch (const std::exception & e)
    {
        throw Exception(error_code, "cwida/PDX {}: {}", what, e.what());
    }
}

void checkParams(const PdxIndexParams & params)
{
    if (params.dimensions == 0 || params.dimensions > PDX_MAX_ROTATION_DIMENSIONS)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports dimensions from 1 up to {}, got {}", PDX_MAX_ROTATION_DIMENSIONS, params.dimensions);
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
/// index. Zero-byte requests bypass `Allocator`, which does not expect them. It must outlive the indexes
/// (`PDXIndexConfig::allocator`).
class PdxMemoryAllocator final : public PDX::MemoryAllocator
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

PDX::MemoryAllocator & getPdxMemoryAllocator()
{
    static PdxMemoryAllocator instance;
    return instance;
}

/// The one pruner per (dimensions, seed, kind) that holds the ADSampling rotation matrix, shared by all granules and
/// queries of the process through `PdxPrunerCache`.
PdxPrunerCache::PrunerPtr getSharedPruner(const PdxIndexParams & params)
{
    return PdxPrunerCache::instance().getOrCreate({.dimensions = params.dimensions, .seed = params.rotation_seed, .kind = params.rotation_kind});
}

class PdxCwidaGranuleIndex final : public IPdxGranuleIndex
{
public:
    PdxCwidaGranuleIndex(
        const PdxIndexParams & params_,
        PdxIndexKind kind_,
        size_t num_vectors_,
        PdxPrunerCache::PrunerPtr pruner_,
        std::unique_ptr<skmeans::ParallelExecutor> executor_,
        std::unique_ptr<PDX::IPDXIndex> index_)
        : params(params_)
        , kind(kind_)
        , num_vectors(num_vectors_)
        , pruner(std::move(pruner_))
        , executor(std::move(executor_))
        , index(std::move(index_))
    {
    }

    [[nodiscard]] VectorSimilarityMethod method() const override { return VectorSimilarityMethod::PDX; }
    [[nodiscard]] UInt32 dimensions() const override { return params.dimensions; }
    [[nodiscard]] size_t numVectors() const override { return num_vectors; }

    [[nodiscard]] size_t memoryUsageBytes() const override
    {
        /// The pruners are shared between the granules and not included.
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
            std::unique_ptr<PDX::PredicateEvaluator> evaluator;
            if (request.passing_row_ids)
                evaluator = index->CreateSharedPredicateEvaluator(*request.passing_row_ids);
            std::unique_ptr<PDX::IIterativeSearch> cursor = evaluator
                ? index->BeginIterativeSearchWithSharedEvaluator(query, k, heap, *evaluator, /*is_query_transformed=*/true, &order)
                : index->BeginIterativeSearch(query, k, heap, /*passing_row_ids=*/nullptr, /*is_query_transformed=*/true, &order);
            /// The cursor skips the clusters without (passing) vectors.
            auto is_skipped = [&](UInt32 cluster)
            {
                return kind == PdxIndexKind::IVF && (index->GetClusterSize(cluster) == 0 || (evaluator && evaluator->n_passing_tuples[cluster] == 0));
            };
            size_t order_position = 0;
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
                while (is_skipped(order[order_position]))
                    ++order_position;
                vectors_in_probed_clusters += index->GetClusterSize(order[order_position]);
                ++order_position;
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
            stats.shared_bound_tightened = shared_bound->merge(*result.distances);
        }
        return result;
    }

private:
    const PdxIndexParams params;
    const PdxIndexKind kind;
    const size_t num_vectors;
    /// Referenced by `index`, so it must outlive it (members are destroyed in reverse order).
    const PdxPrunerCache::PrunerPtr pruner;
    /// The executor the index was built with (`PdxBuildExecutor`, only in granules built by this process), which
    /// the index also asks for when it is saved, so it is destroyed after the index. nullptr in loaded granules: the
    /// library owns a serial one then.
    const std::unique_ptr<skmeans::ParallelExecutor> executor;
    const std::unique_ptr<PDX::IPDXIndex> index;
};

/// Reads the head of a library stream (`IPDXIndex::SaveToStream`) up to the vectors and checks everything the library uses as
/// a size, an offset or an index without a check of its own. Returns the consumed bytes, which are then replayed to the
/// library. The layout belongs to this version of the format:
static_assert(PDX::PDX_SERIALIZATION_VERSION == 6);

class PdxStreamHeadValidator
{
public:
    PdxStreamHeadValidator(const PdxIndexParams & params_, PdxIndexKind kind_, size_t num_vectors_, ReadBuffer & in_)
        : params(params_)
        , kind(kind_)
        , num_vectors(num_vectors_)
        , in(in_)
    {
    }

    VectorWithMemoryTracking<char> validate()
    {
        readConfig();
        if (kind == PdxIndexKind::Flat)
            readFlat();
        else
            readIVF();
        return std::move(head);
    }

private:
    static constexpr size_t READ_STEP = 1 << 20;

    static void check(bool condition, std::string_view what)
    {
        if (!condition)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Vector similarity index granule is corrupted: invalid {} in the pdx payload. Please drop the index and create it again.", what);
    }

    /// Grows the buffer only as far as there is data to read.
    const char * readBytes(size_t size)
    {
        const size_t begin = head.size();
        for (size_t done = 0; done < size;)
        {
            const size_t step = std::min(READ_STEP, size - done);
            head.resize(begin + done + step);
            in.readStrict(head.data() + begin + done, step);
            done += step;
        }
        return head.data() + begin;
    }

    template <typename T>
    T read()
    {
        return unalignedLoad<T>(readBytes(sizeof(T)));
    }

    void readConfig()
    {
        check(read<UInt8>() == PDX::PDX_SERIALIZATION_VERSION, "format version");
        const auto type = kind == PdxIndexKind::Flat ? PDX::PDXIndexType::PDX_FLAT : PDX::PDXIndexType::PDX_F32;
        check(read<UInt8>() == PDX::MakeIndexTypeByte(type, PDX::CentroidQuantization::F32), "index type");
        check(read<UInt32>() == params.dimensions, "number of dimensions");
        const auto metric = params.metric_kind == PdxMetricKind::COSINE ? PDX::DistanceMetric::COSINE : PDX::DistanceMetric::L2SQ;
        check(read<UInt8>() == static_cast<UInt8>(metric), "distance metric");
        readBytes(sizeof(UInt32) * 3); /// seed, num_clusters, num_meso_clusters
        readBytes(sizeof(UInt8) + sizeof(float) + sizeof(UInt32)); /// normalize, sampling_fraction, kmeans_iters
        readBytes(sizeof(UInt8) + sizeof(UInt32) + sizeof(UInt8)); /// hierarchical_indexing, n_threads, is_data_transformed
        check(read<UInt64>() == 0, "base row id");
        readBytes(sizeof(UInt32)); /// max_cluster_size
        check(read<UInt8>() == 0, "sketch flag");
    }

    void readFlat()
    {
        check(read<UInt32>() == params.dimensions, "number of dimensions");
        readBytes(sizeof(UInt8)); /// is_normalized
        check(read<UInt64>() == num_vectors, "number of vectors");

        std::vector<bool> seen;
        for (size_t i = 0; i < num_vectors; ++i)
        {
            const UInt32 row = read<UInt32>();
            check(row < num_vectors, "row id");
            if (row >= seen.size())
                seen.resize(row + 1);
            check(!seen[row], "row id");
            seen[row] = true;
        }
    }

    void readIVF()
    {
        const auto split = PDX::GetPDXDimensionSplit(params.dimensions);
        check(read<UInt32>() == params.dimensions, "number of dimensions");
        check(read<UInt32>() == split.vertical_dimensions, "number of vertical dimensions");
        check(read<UInt32>() == split.horizontal_dimensions, "number of horizontal dimensions");
        const UInt32 num_clusters = read<UInt32>();
        check(num_clusters > 0 && num_clusters <= num_vectors, "number of clusters");
        check(read<UInt8>() == 0, "sketch flag");

        const size_t bytes_per_vector = params.dimensions * sizeof(float) + sizeof(UInt32);
        std::vector<std::pair<UInt64, UInt64>> cluster_ranges; /// offset and size of the non-empty clusters
        UInt64 total_vectors = 0;
        for (UInt32 cluster = 0; cluster < num_clusters; ++cluster)
        {
            const UInt32 cluster_vectors = read<UInt32>();
            const UInt32 capacity = read<UInt32>();
            const UInt64 offset = read<UInt64>();
            /// A built cluster has one free slot (`expect_appends = false`).
            check(capacity >= cluster_vectors && capacity - cluster_vectors <= 1, "cluster capacity");
            total_vectors += cluster_vectors;
            if (cluster_vectors > 0)
                cluster_ranges.emplace_back(offset, cluster_vectors * bytes_per_vector);
        }
        check(total_vectors == num_vectors, "number of vectors");

        std::sort(cluster_ranges.begin(), cluster_ranges.end());
        UInt64 expected_offset = 0;
        for (const auto & [offset, size] : cluster_ranges)
        {
            check(offset == expected_offset, "cluster offset");
            expected_offset += size;
        }

        readBytes(sizeof(UInt8)); /// is_normalized
        const size_t num_values = static_cast<size_t>(num_clusters) * params.dimensions;
        const char * centroids = readBytes(num_values * sizeof(float));
        for (size_t i = 0; i < num_values; ++i)
            check(std::isfinite(unalignedLoad<float>(centroids + i * sizeof(float))), "centroid");

        /// The mapping row id -> (cluster, position) is checked against the clusters in `validateRowIds`.
        check(read<UInt64>() == num_vectors, "number of row ids");
        readBytes(num_vectors * 2 * sizeof(UInt32));
    }

    const PdxIndexParams & params;
    const PdxIndexKind kind;
    const size_t num_vectors;
    ReadBuffer & in;
    VectorWithMemoryTracking<char> head;
};

/// Checks that the clusters and the row id mapping are inverse to each other: the row ids become row numbers of the part,
/// the mapping indexes the clusters in a pre-filtered search. The number of vectors was checked before the load.
void validateRowIds(const PDX::IPDXIndex & index, size_t num_vectors)
{
    for (UInt32 cluster = 0; cluster < index.GetNumClusters(); ++cluster)
    {
        const std::vector<uint32_t> row_ids = index.GetClusterRowIds(cluster);
        for (size_t position = 0; position < row_ids.size(); ++position)
        {
            if (row_ids[position] >= num_vectors || index.GetRowIdMapping(row_ids[position]) != std::pair<uint32_t, uint32_t>(cluster, position))
                throw Exception(ErrorCodes::INCORRECT_DATA, "Vector similarity index granule is corrupted: invalid row id in the pdx payload. Please drop the index and create it again.");
        }
    }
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

    PdxPrunerCache::PrunerPtr pruner = getSharedPruner(params);

    /// A different compiler, library version or floating point contraction produces another rotation matrix, and such
    /// a granule must not be searched with the regenerated one.
    if (!PdxPrunerCache::fingerprintMatches(*pruner, persisted_fingerprint))
        throw Exception(ErrorCodes::INCORRECT_DATA,
            "Vector similarity index granule was built by an incompatible build (rotation fingerprint mismatch: stored [{}], regenerated [{}]). Please drop the index and create it again.",
            fmt::join(persisted_fingerprint, ", "), fmt::join(PdxPrunerCache::fingerprint(*pruner), ", "));

    const auto kind = static_cast<PdxIndexKind>(kind_raw);
    VectorWithMemoryTracking<char> head = PdxStreamHeadValidator(params, kind, num_vectors, in).validate();

    std::unique_ptr<PDX::IPDXIndex> index;
    {
        ReadBufferStreamBuf streambuf(in, std::move(head));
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

    validateRowIds(*index, num_vectors);

    return std::make_shared<PdxCwidaGranuleIndex>(
        params, kind, num_vectors, std::move(pruner), /*executor=*/nullptr, std::move(index));
}

/// `skmeans::ParallelExecutor` of the build over the global thread pool that builds vector similarity indexes, shared with
/// the HNSW builds. Runs in the calling thread if there is no pool or it has a single thread. Every parallel loop is a
/// cancellation point, like every row of an HNSW build. The library never nests `ParallelFor`.
class PdxBuildExecutor final : public skmeans::ParallelExecutor
{
public:
    PdxBuildExecutor(ThreadPool * pool_, size_t workers_)
        : pool(pool_)
        , workers(workers_)
    {
    }

    [[nodiscard]] size_t NumWorkers() const override { return workers; }

    void ParallelFor(size_t n, const std::function<void(size_t, size_t, size_t)> & fn) override
    {
        CurrentThread::checkIfNotCancelled();

        if (n == 0)
            return;
        const size_t threads = std::min(workers, n);
        if (threads == 1)
        {
            fn(0, n, 0);
            return;
        }
        /// The runner waits for every scheduled task in its destructor as well, so `fn` outlives the tasks.
        ThreadPoolCallbackRunnerLocal<void> runner(*pool, ThreadName::MERGETREE_VECTOR_SIM_INDEX);
        for (size_t worker = 0; worker < threads; ++worker)
            runner.enqueueAndKeepTrack([&fn, n, threads, worker] { fn(n * worker / threads, n * (worker + 1) / threads, worker); });
        runner.waitForAllToFinishAndRethrowFirstError();
    }

private:
    ThreadPool * pool;
    const size_t workers;
};

std::unique_ptr<skmeans::ParallelExecutor> makeBuildExecutor()
{
    ContextPtr context = Context::getGlobalContextInstance();
    if (!context)
        return std::make_unique<PdxBuildExecutor>(nullptr, 1);
    size_t workers = context->getServerSettings()[ServerSetting::max_build_vector_similarity_index_thread_pool_size];
    if (workers == 0)
        workers = getNumberOfCPUCoresToUse();
    return std::make_unique<PdxBuildExecutor>(&context->getBuildVectorSimilarityIndexThreadPool(), workers);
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
    const PdxIndexParams & params, const PDX::ADSamplingPruner & pruner, skmeans::ParallelExecutor * executor, VectorWithMemoryTracking<float> & embeddings, size_t rows)
{
    const size_t dimensions = params.dimensions;

    if (params.metric_kind == PdxMetricKind::COSINE)
    {
        for (size_t row = 0; row < rows; ++row)
        {
            float * vector = embeddings.data() + row * dimensions;
            const double inverse_norm = getPdxInverseNorm(vector, dimensions);
            for (size_t i = 0; i < dimensions; ++i)
                vector[i] = static_cast<float>(static_cast<double>(vector[i]) * inverse_norm);
        }
    }

    const size_t block_rows = std::min(rows, PDX_PREPROCESS_BLOCK_ROWS);
    VectorWithMemoryTracking<float> scratch(block_rows * dimensions);
    pdxCall(ErrorCodes::LOGICAL_ERROR, "PreprocessEmbeddings", [&]
    {
        for (size_t begin = 0; begin < rows; begin += block_rows)
        {
            const size_t count = std::min(block_rows, rows - begin);
            float * block = embeddings.data() + begin * dimensions;
            pruner.PreprocessEmbeddings(block, scratch.data(), count, executor);
            std::memcpy(block, scratch.data(), count * dimensions * sizeof(float));
        }
    });
}

PdxGranuleIndexPtr buildCwidaGranuleIndex(const PdxIndexParams & params, VectorWithMemoryTracking<float> && embeddings, size_t rows)
{
    checkParams(params);
    if (rows == 0)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot build a pdx granule index without rows");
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
    VectorWithMemoryTracking<float>().swap(embeddings);

    return std::make_shared<PdxCwidaGranuleIndex>(params, kind, rows, pruner, std::move(executor), std::move(index));
}

PdxPreparedQuery prepareCwidaQuery(const PdxIndexParams & params, const std::vector<float> & raw)
{
    checkParams(params);

    /// Same transformation as the library applies to the indexed vectors: normalize for the cosine metric, then rotate.
    std::vector<float> normalized = raw;
    if (params.metric_kind == PdxMetricKind::COSINE)
    {
        const double inverse_norm = getPdxInverseNorm(raw.data(), raw.size());
        for (float & value : normalized)
            value = static_cast<float>(static_cast<double>(value) * inverse_norm);
    }

    PdxPreparedQuery query{.method = VectorSimilarityMethod::PDX, .metric_kind = params.metric_kind, .data = std::vector<float>(params.dimensions)};
    PdxPrunerCache::PrunerPtr pruner = getSharedPruner(params);
    pdxCall(ErrorCodes::LOGICAL_ERROR, "PreprocessQuery", [&] { pruner->PreprocessQuery(normalized.data(), query.data.data()); });
    return query;
}

}

/// Larger vectors would give infinite distances and NaN centroids.
static void checkMagnitude(const PdxIndexParams & params, const float * vector, int error_code)
{
    if (params.metric_kind == PdxMetricKind::L2SQ && getPdxSquaredNorm(vector, params.dimensions) > PDX_MAX_SQUARED_NORM)
        throw Exception(error_code, "The magnitude of a vector is too large for the pdx vector similarity index with L2Distance, the maximum is {}", std::sqrt(PDX_MAX_SQUARED_NORM));
}

PdxGranuleIndexPtr buildPdxGranuleIndex(VectorSimilarityMethod method, const PdxIndexParams & params, VectorWithMemoryTracking<float> && embeddings, size_t rows)
{
    if (embeddings.size() != rows * params.dimensions)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Cannot build a pdx granule index from {} values for {} rows of {} dimensions", embeddings.size(), rows, params.dimensions);
    for (size_t row = 0; row < rows; ++row)
        checkMagnitude(params, embeddings.data() + row * params.dimensions, ErrorCodes::INCORRECT_DATA);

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
    if (raw.size() != params.dimensions)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The reference vector has {} dimensions, the index {}", raw.size(), params.dimensions);
    checkMagnitude(params, raw.data(), ErrorCodes::BAD_ARGUMENTS);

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
