#include <Storages/MergeTree/MergeTreeIndexVectorSimilarity.h>

#if USE_USEARCH

#include <usearch/index_plugins.hpp>
#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>
#include <Columns/ColumnArray.h>
#include <Columns/ColumnsNumber.h>
#include <Common/BitHelpers.h>
#include <Common/CurrentThread.h>
#include <Common/ThreadStatus.h>
#include <Common/setThreadName.h>
#include <Common/formatReadable.h>
#include <Common/getNumberOfCPUCoresToUse.h>
#include <Common/logger_useful.h>
#include <Common/quoteString.h>
#include <Common/threadPoolCallbackRunner.h>
#include <Common/typeid_cast.h>
#include <Core/Field.h>
#include <Core/ServerSettings.h>
#include <Core/Settings.h>
#include <Core/SettingsEnums.h>
#include <DataTypes/DataTypeArray.h>
#include <IO/ReadHelpers.h>
#include <IO/WriteHelpers.h>
#include <Interpreters/Context.h>
#include <Interpreters/ProcessList.h>
#include <Interpreters/castColumn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <ranges>
#include <string_view>
#include <utility>

#include <fmt/ranges.h>

namespace ProfileEvents
{
    extern const Event USearchAddCount;
    extern const Event USearchAddVisitedMembers;
    extern const Event USearchAddComputedDistances;
    extern const Event USearchSearchCount;
    extern const Event USearchSearchVisitedMembers;
    extern const Event USearchSearchComputedDistances;
    extern const Event PDXSearchCount;
    extern const Event PDXSearchScannedValues;
    extern const Event PDXSearchPrunedVectors;
    extern const Event PDXSearchClustersTotal;
    extern const Event PDXSearchClustersProbed;
    extern const Event PDXSearchVectorsInProbedClusters;
    extern const Event PDXSearchFlatGranules;
    extern const Event PDXSearchFilteredCount;
    extern const Event VectorSearchSharedBoundTightenings;
    extern const Event VectorSearchSharedBoundSeededGranules;
    extern const Event VectorSearchCandidatesReturned;
    extern const Event PDXSearchKernelVariantMismatch;
}

namespace DB
{

namespace Setting
{
    extern const SettingsUInt64 hnsw_candidate_list_size_for_search;
    extern const SettingsFloat vector_search_index_fetch_multiplier;
    extern const SettingsUInt64 max_limit_for_vector_search_queries;
    extern const SettingsUInt64 vector_search_pdx_n_probe;
    extern const SettingsBool vector_search_pdx_prefilter_by_primary_key;
    extern const SettingsVectorSearchPdxKernels vector_search_pdx_kernels;
    extern const SettingsBool vector_search_with_rescoring;
}

namespace ServerSetting
{
    extern const ServerSettingsUInt64 max_build_vector_similarity_index_thread_pool_size;
}

namespace ErrorCodes
{
    extern const int FORMAT_VERSION_TOO_OLD;
    extern const int ILLEGAL_COLUMN;
    extern const int INCORRECT_DATA;
    extern const int INCORRECT_NUMBER_OF_COLUMNS;
    extern const int INCORRECT_QUERY;
    extern const int INVALID_SETTING_VALUE;
    extern const int LOGICAL_ERROR;
    extern const int NOT_IMPLEMENTED;
}

namespace
{

std::set<String> methods()
{
    std::set<String> result = {"hnsw"};
#if USE_PDX
    result.insert("pdx");
    result.insert("pdx_bond");
#endif
    return result;
}

bool isPdxMethod(VectorSimilarityMethod method)
{
    return method == VectorSimilarityMethod::PDX || method == VectorSimilarityMethod::PDX_BOND;
}

PdxKernelVariant toPdxKernelVariant(VectorSearchPdxKernels kernels)
{
    switch (kernels)
    {
        case VectorSearchPdxKernels::AUTO:
            return PdxKernelVariant::Auto;
        case VectorSearchPdxKernels::SCALAR:
            return PdxKernelVariant::Scalar;
    }
    std::unreachable();
}

#if USE_PDX
/// The `pdx` kernels a granule is loaded with: the setting `vector_search_pdx_kernels` of the query that loads it
/// (granules are loaded into the vector similarity index cache by the index analysis of a query), `Auto` without a
/// query context (e.g. a tool that reads the index outside a query).
PdxKernelVariant pdxKernelVariantOfCurrentQuery()
{
    if (!CurrentThread::isInitialized())
        return PdxKernelVariant::Auto;
    const ThreadGroupPtr group = CurrentThread::getGroup();
    if (!group)
        return PdxKernelVariant::Auto;
    const ContextPtr query_context = group->query_context.lock();
    if (!query_context)
        return PdxKernelVariant::Auto;
    return toPdxKernelVariant(query_context->getSettingsRef()[Setting::vector_search_pdx_kernels]);
}
#endif

/// Maps from user-facing name to internal name
const std::unordered_map<String, unum::usearch::metric_kind_t> distanceFunctionToMetricKind = {
    {"L2Distance", unum::usearch::metric_kind_t::l2sq_k},
    {"cosineDistance", unum::usearch::metric_kind_t::cos_k},
    {"dotProduct", unum::usearch::metric_kind_t::ip_k}};

/// Maps from user-facing name to internal name
const std::unordered_map<String, unum::usearch::scalar_kind_t> quantizationToScalarKind = {
    {"f64", unum::usearch::scalar_kind_t::f64_k},
    {"f32", unum::usearch::scalar_kind_t::f32_k},
    {"f16", unum::usearch::scalar_kind_t::f16_k},
    {"bf16", unum::usearch::scalar_kind_t::bf16_k},
    {"i8", unum::usearch::scalar_kind_t::i8_k},
    {"b1", unum::usearch::scalar_kind_t::b1x8_k}};
/// Usearch provides more quantizations but ^^ above ones seem the only ones comprehensively supported across all distance functions.

/// Limits as in Lucene.
constexpr UInt64 max_hnsw_max_connections_per_layer = 512;
constexpr UInt64 max_hnsw_candidate_list_size_for_construction = 3200;

template<typename T>
concept is_set = std::same_as<T, std::set<typename T::key_type, typename T::key_compare, typename T::allocator_type>>;

template<typename T>
concept is_unordered_map = std::same_as<T, std::unordered_map<typename T::key_type, typename T::mapped_type, typename T::hasher, typename T::key_equal, typename T::allocator_type>>;

template <typename T>
String joinByComma(const T & t)
{
    if constexpr (is_set<T>)
    {
        return fmt::format("{}", fmt::join(t, ", "));
    }
    else if constexpr (is_unordered_map<T>)
    {
        auto keys = std::views::keys(t);
        return fmt::format("{}", fmt::join(keys, ", "));
    }
    std::unreachable();
}

VectorSimilarityMethod methodFromString(const String & method)
{
    if (method == "hnsw")
        return VectorSimilarityMethod::HNSW;
    if (method == "pdx")
        return VectorSimilarityMethod::PDX;
    if (method == "pdx_bond")
        return VectorSimilarityMethod::PDX_BOND;

    throw Exception(ErrorCodes::INCORRECT_DATA, "Unknown vector similarity method {}", method);
}

String methodToString(VectorSimilarityMethod method)
{
    switch (method)
    {
        case VectorSimilarityMethod::HNSW:
            return "hnsw";
        case VectorSimilarityMethod::PDX:
            return "pdx";
        case VectorSimilarityMethod::PDX_BOND:
            return "pdx_bond";
    }
    std::unreachable();
}

PdxMetricKind getPdxMetricKind(unum::usearch::metric_kind_t metric_kind)
{
    switch (metric_kind)
    {
        case unum::usearch::metric_kind_t::l2sq_k:
            return PdxMetricKind::L2SQ;
        case unum::usearch::metric_kind_t::cos_k:
            return PdxMetricKind::COSINE;
        default:
            throw Exception(ErrorCodes::INCORRECT_DATA, "Vector similarity methods 'pdx' and 'pdx_bond' support only L2Distance and cosineDistance");
    }
}
}

USearchIndexWithSerialization::USearchIndexWithSerialization(
    size_t dimensions,
    unum::usearch::metric_kind_t metric_kind,
    unum::usearch::scalar_kind_t scalar_kind,
    UsearchHnswParams usearch_hnsw_params)
{
    USearchIndex::metric_t metric(dimensions, metric_kind, scalar_kind);

    unum::usearch::index_dense_config_t config(usearch_hnsw_params.connectivity, usearch_hnsw_params.expansion_add, default_expansion_search);
    config.enable_key_lookups = false; /// we don't do row-to-vector lookups

    auto result = USearchIndex::make(metric, config);
    if (!result)
        throw Exception(ErrorCodes::INCORRECT_DATA, "Could not create vector similarity index. Error: {}", result.error.release());
    swap(result.index);
}

void USearchIndexWithSerialization::serialize(WriteBuffer & ostr) const
{
    auto callback = [&ostr](void * from, size_t n)
    {
        /// USearch may call callback from noexcept function
        try
        {
            ostr.write(reinterpret_cast<const char *>(from), n);
            return true;
        }
        catch (...)
        {
            tryLogCurrentException("VectorSimilarityIndex", "An error while serializing USearch index");
            return false;
        }
    };

    if (auto result = Base::save_to_stream(callback); !result)
        throw Exception(ErrorCodes::INCORRECT_DATA, "Could not save vector similarity index. Error: {}", result.error.release());
}

void USearchIndexWithSerialization::deserialize(ReadBuffer & istr)
{
    auto callback = [&istr](void * from, size_t n)
    {
        /// USearch may call callback from noexcept function
        try
        {
            istr.readStrict(reinterpret_cast<char *>(from), n);
            return true;
        }
        catch (...)
        {
            tryLogCurrentException("VectorSimilarityIndex", "An error while deserializing USearch index");
            return false;
        }
    };

    if (auto result = Base::load_from_stream(callback); !result)
        /// See the comment in MergeTreeIndexGranuleVectorSimilarity::deserializeBinary why we throw here
        throw Exception(ErrorCodes::INCORRECT_DATA, "Could not load vector similarity index. Please drop the index and create it again. Error: {}", result.error.release());

    /// USearch pre-allocates internal data structures for at most N threads. This makes the implicit assumption that the caller (this
    /// class) uses at most this number of threads. The problem here is that there is no such guarantee in ClickHouse because of potential
    /// oversubscription. Therefore, set N as 2 * the available cores - that should be pretty safe. In the unlikely case there are still
    /// more threads at runtime than this limit, we patched usearch to return an error.
    try_reserve(unum::usearch::index_limits_t(limits().members, 2 * getNumberOfCPUCoresToUse()));
}

USearchIndexWithSerialization::Statistics USearchIndexWithSerialization::getStatistics() const
{
    USearchIndex::stats_t global_stats = Base::stats();

    Statistics statistics = {
        .max_level = max_level(),
        .connectivity = connectivity(),
        .size = size(),
        .capacity = capacity(),
        .memory_usage = memory_usage(),
        .bytes_per_vector = bytes_per_vector(),
        .scalar_words = scalar_words(),
        .nodes = global_stats.nodes,
        .edges = global_stats.edges,
        .max_edges = global_stats.max_edges,
        .level_stats = {}};

    for (size_t i = 0; i < statistics.max_level; ++i)
        statistics.level_stats.push_back(Base::stats(i));

    return statistics;
}

String USearchIndexWithSerialization::Statistics::toString() const
{
    return fmt::format("max_level = {}, connectivity = {}, size = {}, capacity = {}, memory_usage = {}, bytes_per_vector = {}, scalar_words = {}, nodes = {}, edges = {}, max_edges = {}",
            max_level, connectivity, size, capacity, ReadableSize(memory_usage), bytes_per_vector, scalar_words, nodes, edges, max_edges);

}

size_t USearchIndexWithSerialization::memoryUsageBytes() const
{
    /// Memory consumption is extremely high, asked in Discord: https://discord.com/channels/1063947616615923875/1064496121520590878/1309266814299144223
    return Base::memory_usage();
}

MergeTreeIndexGranuleVectorSimilarity::MergeTreeIndexGranuleVectorSimilarity(
    const String & index_name_,
    VectorSimilarityMethod method_,
    unum::usearch::metric_kind_t metric_kind_,
    unum::usearch::scalar_kind_t scalar_kind_,
    UsearchHnswParams usearch_hnsw_params_,
    const PdxIndexParams & pdx_params_)
    : MergeTreeIndexGranuleVectorSimilarity(
        index_name_,
        method_,
        metric_kind_,
        scalar_kind_,
        usearch_hnsw_params_,
        pdx_params_,
        nullptr,
        nullptr)
{
}

MergeTreeIndexGranuleVectorSimilarity::MergeTreeIndexGranuleVectorSimilarity(
    const String & index_name_,
    VectorSimilarityMethod method_,
    unum::usearch::metric_kind_t metric_kind_,
    unum::usearch::scalar_kind_t scalar_kind_,
    UsearchHnswParams usearch_hnsw_params_,
    const PdxIndexParams & pdx_params_,
    USearchIndexWithSerializationPtr hnsw_index_,
    PdxGranuleIndexPtr pdx_index_)
    : index_name(index_name_)
    , method(method_)
    , metric_kind(metric_kind_)
    , scalar_kind(scalar_kind_)
    , usearch_hnsw_params(usearch_hnsw_params_)
    , pdx_params(pdx_params_)
    , hnsw_index(std::move(hnsw_index_))
    , pdx_index(std::move(pdx_index_))
{
}

bool MergeTreeIndexGranuleVectorSimilarity::empty() const
{
    if (method == VectorSimilarityMethod::HNSW)
        return !hnsw_index || hnsw_index->size() == 0;

    return !pdx_index;
}

size_t MergeTreeIndexGranuleVectorSimilarity::memoryUsageBytes() const
{
    if (method == VectorSimilarityMethod::HNSW)
        return hnsw_index->memoryUsageBytes();

    return pdx_index ? pdx_index->memoryUsageBytes() : 0;
}

void MergeTreeIndexGranuleVectorSimilarity::serializeBinary(WriteBuffer & ostr) const
{
    LOG_TRACE(logger, "Start writing vector similarity index");

    if (empty())
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Attempt to write empty vector similarity index {}", backQuote(index_name));

    writeIntBinary(FILE_FORMAT_VERSION, ostr);
    writeIntBinary(static_cast<UInt8>(method), ostr);

    if (method == VectorSimilarityMethod::HNSW)
    {
        /// Number of dimensions is required in the index constructor,
        /// so it must be written and read separately from the other part
        writeIntBinary(static_cast<UInt64>(hnsw_index->dimensions()), ostr);
        hnsw_index->serialize(ostr);
        auto statistics = hnsw_index->getStatistics();
        LOG_TRACE(logger, "Wrote vector similarity index (method={}): {}", methodToString(method), statistics.toString());
    }
    else
    {
        /// `empty` checked above that the PDX index exists.
        writeIntBinary(static_cast<UInt64>(pdx_index->dimensions()), ostr);
        pdx_index->serialize(ostr);
        LOG_TRACE(
            logger,
            "Wrote vector similarity index (method={}, dimensions={}, vectors={})",
            methodToString(method),
            pdx_index->dimensions(),
            pdx_index->numVectors());
    }
}

void MergeTreeIndexGranuleVectorSimilarity::deserializeBinary(ReadBuffer & istr, MergeTreeIndexVersion /*version*/)
{
    LOG_TRACE(logger, "Start loading vector similarity index");

    UInt64 file_version = 0;
    readIntBinary(file_version, istr);
    if (file_version == 2)
        throw Exception(
            ErrorCodes::FORMAT_VERSION_TOO_OLD,
            "Vector similarity index could not be loaded because it was written in the intermediate format version 2 of the PDX prototype (current version: {}). Please drop the index and create it again.",
            FILE_FORMAT_VERSION);
    if (file_version != 1 && file_version != FILE_FORMAT_VERSION)
        throw Exception(
            ErrorCodes::FORMAT_VERSION_TOO_OLD,
            "Vector similarity index could not be loaded because its version is too old (current version: {}, persisted version: {}). Please drop the index and create it again.",
            FILE_FORMAT_VERSION, file_version);
        /// More fancy error handling would be: Set a flag on the index that it failed to load. During usage return all granules, i.e.
        /// behave as if the index does not exist. Since format changes are expected to happen only rarely and it is "only" an index, keep it simple for now.

    /// Version 1 has no method tag: it is always HNSW.
    auto persisted_method = VectorSimilarityMethod::HNSW;
    if (file_version >= 3)
    {
        UInt8 method_raw = 0;
        readIntBinary(method_raw, istr);
        if (method_raw > static_cast<UInt8>(VectorSimilarityMethod::PDX_BOND))
            throw Exception(ErrorCodes::INCORRECT_DATA, "Unknown vector similarity method tag {}", static_cast<UInt64>(method_raw));
        persisted_method = static_cast<VectorSimilarityMethod>(method_raw);
    }

    if (persisted_method != method)
    {
        throw Exception(
            ErrorCodes::INCORRECT_DATA,
            "Vector similarity index method mismatch (expected {}, got {}). Please drop the index and create it again.",
            methodToString(method),
            methodToString(persisted_method));
    }

    UInt64 dimensions = 0;
    readIntBinary(dimensions, istr);
    if (method == VectorSimilarityMethod::HNSW)
    {
        hnsw_index = std::make_shared<USearchIndexWithSerialization>(dimensions, metric_kind, scalar_kind, usearch_hnsw_params);
        hnsw_index->deserialize(istr);
        auto statistics = hnsw_index->getStatistics();
        LOG_TRACE(logger, "Loaded vector similarity index (method={}): {}", methodToString(method), statistics.toString());
    }
    else
    {
#if USE_PDX
        if (dimensions != pdx_params.dimensions)
            throw Exception(
                ErrorCodes::INCORRECT_DATA,
                "Vector similarity index granule has {} dimensions but the index definition has {}. Please drop the index and create it again.",
                dimensions, pdx_params.dimensions);
        pdx_index = loadPdxGranuleIndex(method, pdx_params, istr, pdxKernelVariantOfCurrentQuery());
        LOG_TRACE(
            logger,
            "Loaded vector similarity index (method={}, dimensions={}, vectors={}, kernels={})",
            methodToString(method),
            pdx_index->dimensions(),
            pdx_index->numVectors(),
            toString(pdx_index->kernelVariant()));
#else
        throw Exception(ErrorCodes::NOT_IMPLEMENTED, "PDX support is not compiled");
#endif
    }
}

MergeTreeIndexAggregatorVectorSimilarity::MergeTreeIndexAggregatorVectorSimilarity(
    const String & index_name_,
    const Block & index_sample_block_,
    VectorSimilarityMethod method_,
    UInt64 dimensions_,
    unum::usearch::metric_kind_t metric_kind_,
    unum::usearch::scalar_kind_t scalar_kind_,
    UsearchHnswParams usearch_hnsw_params_,
    const PdxIndexParams & pdx_params_)
    : index_name(index_name_)
    , index_sample_block(index_sample_block_)
    , method(method_)
    , dimensions(dimensions_)
    , metric_kind(metric_kind_)
    , scalar_kind(scalar_kind_)
    , usearch_hnsw_params(usearch_hnsw_params_)
    , pdx_params(pdx_params_)
{
}

bool MergeTreeIndexAggregatorVectorSimilarity::empty() const
{
    if (method == VectorSimilarityMethod::HNSW)
        return !hnsw_index || hnsw_index->size() == 0;

    /// The PDX index is built in `getGranuleAndReset`, so emptiness is a matter of the accumulated vectors.
    return pdx_rows == 0;
}

MergeTreeIndexGranulePtr MergeTreeIndexAggregatorVectorSimilarity::getGranuleAndReset()
{
    if (method == VectorSimilarityMethod::HNSW)
    {
        auto granule = std::make_shared<MergeTreeIndexGranuleVectorSimilarity>(
            index_name, method, metric_kind, scalar_kind, usearch_hnsw_params, pdx_params, hnsw_index, nullptr);
        hnsw_index = nullptr;
        return granule;
    }

#if USE_PDX
    PdxGranuleIndexPtr pdx_index;
    if (pdx_rows > 0)
        pdx_index = buildPdxGranuleIndex(method, pdx_params, std::move(pdx_embeddings), pdx_rows);
    pdx_embeddings = {};
    pdx_rows = 0;

    return std::make_shared<MergeTreeIndexGranuleVectorSimilarity>(
        index_name, method, metric_kind, scalar_kind, usearch_hnsw_params, pdx_params, nullptr, std::move(pdx_index));
#else
    throw Exception(ErrorCodes::NOT_IMPLEMENTED, "PDX support is not compiled");
#endif
}

namespace
{

/// Check a few things to prevent undefined behavior further down in Usearch
/// - No vector element is +inf, -inf or nan.
/// - In the case of i8 quantization (which is obscure): additionally, the squared vector magnitude must be non-zero and finite.
template <typename T>
void checkVectorIsSane(
    const T * vector,
    size_t dimension,
    unum::usearch::scalar_kind_t scalar_kind,
    int error_code,
    std::string_view context)
{
    double magnitude_squared = 0.0;
    for (size_t i = 0; i != dimension; ++i)
    {
        T casted = static_cast<T>(vector[i]);
        if constexpr (std::is_same_v<T, BFloat16>)
        {
            if (!casted.isFinite())
                throw Exception(error_code,
                    "Vector for vector similarity index ({}) must not contain non-finite values (NaN or Inf)", context);
        }
        else
        {
            if (!std::isfinite(casted))
                throw Exception(error_code,
                    "Vector for vector similarity index ({}) must not contain non-finite values (NaN or Inf)", context);
        }

        if (scalar_kind == unum::usearch::scalar_kind_t::i8_k)
        {
            double v = static_cast<double>(vector[i]);
            magnitude_squared += v * v;
        }
    }

    if (scalar_kind == unum::usearch::scalar_kind_t::i8_k && (magnitude_squared == 0.0 || !std::isfinite(magnitude_squared)))
        throw Exception(error_code,
            "Zero-magnitude or non-finite vectors for vector similarity index ({}) are not supported with `i8` quantization", context);
}

template <typename Column>
void updateImplHNSW(const ColumnArray * column_array, const ColumnArray::Offsets & column_array_offsets, USearchIndexWithSerializationPtr & hnsw_index, size_t dimensions, [[maybe_unused]] unum::usearch::scalar_kind_t scalar_kind, size_t rows)
{
    const auto & column_array_data = column_array->getData();
    const auto & column_array_data_float = typeid_cast<const Column &>(column_array_data);
    const auto & column_array_data_float_data = column_array_data_float.getData();

    /// Check all sizes are the same
    for (size_t row = 0; row < rows - 1; ++row)
        if (column_array_offsets[row + 1] - column_array_offsets[row] != dimensions)
            throw Exception(ErrorCodes::INCORRECT_DATA, "All arrays in column with vector similarity index must have equal length");

    /// Reserving space is mandatory
    size_t max_thread_pool_size = Context::getGlobalContextInstance()->getServerSettings()[ServerSetting::max_build_vector_similarity_index_thread_pool_size];
    if (max_thread_pool_size == 0)
        max_thread_pool_size = getNumberOfCPUCoresToUse();
    unum::usearch::index_limits_t limits(roundUpToPowerOfTwoOrZero(hnsw_index->size() + rows), max_thread_pool_size);
    hnsw_index->reserve(limits);

    /// Vector index creation is slooooow. Add the new rows in parallel. The threadpool is global to avoid oversubscription when multiple
    /// indexes are build simultaneously (e.g. multiple merges run at the same time).
    auto & thread_pool = Context::getGlobalContextInstance()->getBuildVectorSimilarityIndexThreadPool();

    /// The lambda must be declared before the runner so that during stack unwinding
    /// the runner is destroyed first (waits for all tasks) and the lambda is destroyed second.
    auto add_vector_to_index = [&](USearchIndex::vector_key_t key, size_t row)
    {
        /// USearch internally does not check for cancellation, and a single `add` call can take a very long time
        /// under sanitizers. Without this check, KILL QUERY or cancelling a merge cannot stop the index building.
        CurrentThread::checkIfNotCancelled();

        size_t data_offset = (row == 0 ? 0 : column_array_offsets[row - 1]);
        const typename Column::ValueType & value = column_array_data_float_data[data_offset];

        checkVectorIsSane(&value, dimensions, scalar_kind, ErrorCodes::INCORRECT_DATA, "indexed vector");

        unum::usearch::index_dense_t::add_result_t result;

        /// Note: add is thread-safe
        if constexpr (std::is_same_v<Column, ColumnBFloat16>)
        {
            /// bf16 was standardized with C++23 but libcxx does not support it yet.
            /// As a result, ClickHouse and usearch each emulate bf16 and we need to implement some ugly special handling for bf16 below.
            result = hnsw_index->add(key, reinterpret_cast<const unum::usearch::bf16_bits_t *>(&value.raw()));
        }
        else
        {
            static_assert(std::is_same_v<Column, ColumnFloat32> || std::is_same_v<Column, ColumnFloat64>);
            result = hnsw_index->add(key, &value);
        }

        if (!result)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Could not add data to vector similarity index. Error: {}", result.error.release());

        ProfileEvents::increment(ProfileEvents::USearchAddCount);
        ProfileEvents::increment(ProfileEvents::USearchAddVisitedMembers, result.visited_members);
        ProfileEvents::increment(ProfileEvents::USearchAddComputedDistances, result.computed_distances);
    };


    size_t index_size = hnsw_index->size();

    /// Stop waiting at the first error (e.g. cancellation) instead of waiting for every queued row: the pool is shared with
    /// other index builds, so the rest of our rows may sit behind a lot of their work. The runner's destructor drops them.
    std::mutex mutex;
    std::condition_variable finished_or_failed;
    size_t remaining_rows = rows;
    std::exception_ptr first_exception;
    std::atomic<bool> failed = false;
    auto add_row = [&](USearchIndex::vector_key_t key, size_t row)
    {
        if (failed)
            return;
        try
        {
            add_vector_to_index(key, row);
        }
        catch (...)
        {
            std::lock_guard lock(mutex);
            if (!first_exception)
                first_exception = std::current_exception();
            failed = true;
            finished_or_failed.notify_all();
            return;
        }
        std::lock_guard lock(mutex);
        if (--remaining_rows == 0)
            finished_or_failed.notify_all();
    };

    ThreadPoolCallbackRunnerLocal<void> runner(thread_pool, ThreadName::MERGETREE_VECTOR_SIM_INDEX);
    /// Enqueueing can block on a full pool queue for a long time, so it must stop on an error too
    for (size_t row = 0; row < rows && !failed; ++row)
    {
        auto key = static_cast<USearchIndex::vector_key_t>(index_size + row);
        /// Passing add_row by reference is safe because it outlives the runner
        runner.enqueueAndKeepTrack([&add_row, key, row] { add_row(key, row); });
    }

    {
        std::unique_lock lock(mutex);
        finished_or_failed.wait(lock, [&] { return remaining_rows == 0 || first_exception; });
        if (first_exception)
            std::rethrow_exception(first_exception);
    }
    runner.waitForAllToFinishAndRethrowFirstError();
}

}

#if USE_PDX
template <typename Column>
void appendImplPDX(
    const ColumnArray * column_array,
    const ColumnArray::Offsets & column_array_offsets,
    std::vector<float> & pdx_embeddings,
    size_t dimensions,
    size_t rows)
{
    const auto & column_array_data = column_array->getData();
    const auto & column_array_data_float = typeid_cast<const Column &>(column_array_data);
    const auto & column_array_data_float_data = column_array_data_float.getData();

    for (size_t row = 0; row < rows - 1; ++row)
        if (column_array_offsets[row + 1] - column_array_offsets[row] != dimensions)
            throw Exception(ErrorCodes::INCORRECT_DATA, "All arrays in column with vector similarity index must have equal length");

    pdx_embeddings.reserve(pdx_embeddings.size() + rows * dimensions);

    for (size_t row = 0; row < rows; ++row)
    {
        size_t begin = (row == 0 ? 0 : column_array_offsets[row - 1]);
        size_t end = column_array_offsets[row];
        if (end - begin != dimensions)
            throw Exception(ErrorCodes::INCORRECT_DATA, "All arrays in column with vector similarity index must have equal length");

        checkVectorIsSane(&column_array_data_float_data[begin], dimensions, unum::usearch::scalar_kind_t::f32_k, ErrorCodes::INCORRECT_DATA, "indexed vector");

        for (size_t i = begin; i < end; ++i)
            pdx_embeddings.emplace_back(static_cast<float>(column_array_data_float_data[i]));
    }
}
#endif

void MergeTreeIndexAggregatorVectorSimilarity::update(const Block & block, size_t * pos, size_t limit)
{
    if (*pos >= block.rows())
        throw Exception(
            ErrorCodes::LOGICAL_ERROR,
            "The provided position is not less than the number of block rows. Position: {}, Block rows: {}.",
            *pos, block.rows());

    size_t rows_read = std::min(limit, block.rows() - *pos);

    if (rows_read == 0)
        return;

    if (rows_read > std::numeric_limits<UInt32>::max())
        throw Exception(ErrorCodes::INCORRECT_DATA, "Index granularity is too big: more than {} rows per index granule.", std::numeric_limits<UInt32>::max());

    if (index_sample_block.columns() > 1)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected that index is build over a single column");

    const auto & index_column_name = index_sample_block.getByPosition(0).name;

    const auto & index_column = block.getByName(index_column_name).column;
    ColumnPtr column_cut = index_column->cut(*pos, rows_read);

    const auto * column_array = typeid_cast<const ColumnArray *>(column_cut.get());
    if (!column_array)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected Array(Float32|Float64|BFloat16) column");

    if (column_array->empty())
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Array is unexpectedly empty");

    const size_t rows = column_array->size();

    const auto & column_array_offsets = column_array->getOffsets();
    const size_t dimensions_inserted = column_array_offsets[0];

    if (dimensions != dimensions_inserted)
        throw Exception(ErrorCodes::INCORRECT_DATA, "Array values in column with vector similarity index have {} elements, expects {} elements", dimensions_inserted, dimensions);

    if (method == VectorSimilarityMethod::HNSW)
    {
        if (!hnsw_index)
            hnsw_index = std::make_shared<USearchIndexWithSerialization>(dimensions, metric_kind, scalar_kind, usearch_hnsw_params);

        /// We use Usearch's index_dense_t as index type which supports only 4 bio entries according to https://github.com/unum-cloud/usearch/tree/main/cpp
        if (hnsw_index->size() + rows > std::numeric_limits<UInt32>::max())
            throw Exception(ErrorCodes::INCORRECT_DATA, "Size of vector similarity index would exceed 4 billion entries");
    }
#if USE_PDX
    else
    {
        /// Row ids of the PDX indexes are 32-bit
        if (pdx_rows + rows > std::numeric_limits<UInt32>::max())
            throw Exception(ErrorCodes::INCORRECT_DATA, "Size of vector similarity index would exceed 4 billion entries");
    }
#else
    else
    {
        throw Exception(ErrorCodes::NOT_IMPLEMENTED, "PDX support is not compiled");
    }
#endif

    const auto * data_type_array = typeid_cast<const DataTypeArray *>(block.getByName(index_column_name).type.get());
    if (!data_type_array)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected data type Array(Float32|Float64|BFloat16)");

    const TypeIndex nested_type_index = data_type_array->getNestedType()->getTypeId();
    WhichDataType which(nested_type_index);
    if (method == VectorSimilarityMethod::HNSW)
    {
        if (which.isFloat32())
            updateImplHNSW<ColumnFloat32>(column_array, column_array_offsets, hnsw_index, dimensions, scalar_kind, rows);
        else if (which.isFloat64())
            updateImplHNSW<ColumnFloat64>(column_array, column_array_offsets, hnsw_index, dimensions, scalar_kind, rows);
        else if (which.isBFloat16())
            updateImplHNSW<ColumnBFloat16>(column_array, column_array_offsets, hnsw_index, dimensions, scalar_kind, rows);
        else
            throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected data type Array(Float*)");
    }
#if USE_PDX
    else
    {
        if (which.isFloat32())
            appendImplPDX<ColumnFloat32>(column_array, column_array_offsets, pdx_embeddings, dimensions, rows);
        else if (which.isFloat64())
            appendImplPDX<ColumnFloat64>(column_array, column_array_offsets, pdx_embeddings, dimensions, rows);
        else if (which.isBFloat16())
            appendImplPDX<ColumnBFloat16>(column_array, column_array_offsets, pdx_embeddings, dimensions, rows);
        else
            throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected data type Array(Float*)");

        pdx_rows += rows;
    }
#endif


    *pos += rows_read;
}

MergeTreeIndexConditionVectorSimilarity::MergeTreeIndexConditionVectorSimilarity(
    const std::optional<VectorSearchParameters> & parameters_,
    const String & index_column_,
    VectorSimilarityMethod method_,
    unum::usearch::metric_kind_t metric_kind_,
    const PdxIndexParams & pdx_params_,
    ContextPtr context)
    : parameters(parameters_)
    , index_column(index_column_)
    , method(method_)
    , metric_kind(metric_kind_)
    , pdx_params(pdx_params_)
    , expansion_search(context->getSettingsRef()[Setting::hnsw_candidate_list_size_for_search])
    , index_fetch_multiplier(context->getSettingsRef()[Setting::vector_search_index_fetch_multiplier])
    , max_limit(context->getSettingsRef()[Setting::max_limit_for_vector_search_queries])
    , is_rescoring(context->getSettingsRef()[Setting::vector_search_with_rescoring])
    , pdx_n_probe(static_cast<UInt32>(std::min<UInt64>(context->getSettingsRef()[Setting::vector_search_pdx_n_probe], std::numeric_limits<UInt32>::max())))
    , pdx_prefilter_by_primary_key(context->getSettingsRef()[Setting::vector_search_pdx_prefilter_by_primary_key])
    , pdx_kernels(toPdxKernelVariant(context->getSettingsRef()[Setting::vector_search_pdx_kernels]))
{
    static constexpr auto MIN_INDEX_FETCH_MULTIPLIER = 1.0f;
    static constexpr auto MAX_INDEX_FETCH_MULTIPLIER = 1000.0f;

    if (expansion_search == 0)
        throw Exception(ErrorCodes::INVALID_SETTING_VALUE, "Setting 'hnsw_candidate_list_size_for_search' must not be 0");

    if (!std::isfinite(index_fetch_multiplier)
        || index_fetch_multiplier < MIN_INDEX_FETCH_MULTIPLIER || index_fetch_multiplier > MAX_INDEX_FETCH_MULTIPLIER
        || (parameters && !std::isfinite(static_cast<double>(index_fetch_multiplier) * static_cast<double>(parameters->limit))))
            throw Exception(ErrorCodes::INVALID_SETTING_VALUE, "Setting 'vector_search_index_fetch_multiplier' must be greater or equal to {} and less or equal to {}", MIN_INDEX_FETCH_MULTIPLIER, MAX_INDEX_FETCH_MULTIPLIER);

#if USE_PDX
    /// The PDX methods search with a transformed reference vector; it is prepared once here instead of once per granule.
    /// A reference vector of the wrong size is reported in calculateApproximateNearestNeighbors, like for HNSW.
    if (isPdxMethod(method) && !alwaysUnknownOrTrue() && parameters->reference_vector.size() == pdx_params.dimensions)
    {
        checkVectorIsSane(
            parameters->reference_vector.data(), parameters->reference_vector.size(),
            unum::usearch::scalar_kind_t::f32_k, ErrorCodes::INCORRECT_QUERY, "reference vector in the SELECT query");

        std::vector<float> reference_vector(parameters->reference_vector.size());
        for (size_t i = 0; i < reference_vector.size(); ++i)
            reference_vector[i] = static_cast<float>(parameters->reference_vector[i]);

        pdx_query = preparePdxQuery(method, pdx_params, reference_vector);
    }
#endif
}

bool MergeTreeIndexConditionVectorSimilarity::mayBeTrueOnGranule(MergeTreeIndexGranulePtr, const UpdatePartialDisjunctionResultFn & /*update_partial_disjunction_result_fn*/) const
{
    throw Exception(ErrorCodes::LOGICAL_ERROR, "mayBeTrueOnGranule is not supported for vector similarity indexes");
}

bool MergeTreeIndexConditionVectorSimilarity::alwaysUnknownOrTrue() const
{
    if (!parameters)
        return true;

    /// The vector similarity index was build on a specific column.
    /// It can only be used if the ORDER BY clause in the SELECT query is against the same column.
    if (parameters->column != index_column)
        return true;

    /// The vector similarity index was build for a specific distance function.
    /// It can only be used if the ORDER BY clause in the SELECT query uses the same distance function.
    if ((parameters->distance_function == "L2Distance" && metric_kind != unum::usearch::metric_kind_t::l2sq_k)
        || (parameters->distance_function == "cosineDistance" && metric_kind != unum::usearch::metric_kind_t::cos_k && metric_kind != unum::usearch::metric_kind_t::hamming_k)
        || (parameters->distance_function == "dotProduct" && metric_kind != unum::usearch::metric_kind_t::ip_k))
            return true;

    return false;
}

size_t MergeTreeIndexConditionVectorSimilarity::getIndexLimit() const
{
    if (!parameters)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected vector_search_parameters to be set");

    size_t limit = parameters->limit;
    if (parameters->additional_filters_present || is_rescoring)
    {
        /// Additional filters mean post-filtering which means that matches may be removed. To compensate, allow to fetch more rows by a factor.
        /// Similarly, if rescoring is on, fetch more neighbours from the index and pass them for the final re-ranking by ORDER BY ... LIMIT.
        /// The product is compared with the cap while it is still a double: a LIMIT close to the maximum of UInt64 multiplied by the
        /// factor exceeds the range of size_t, and the conversion of such a value is undefined behavior.
        const double scaled_limit = static_cast<double>(limit) * static_cast<double>(index_fetch_multiplier);
        limit = (scaled_limit >= static_cast<double>(max_limit)) ? max_limit : static_cast<size_t>(scaled_limit);
    }
    return limit;
}

size_t MergeTreeIndexConditionVectorSimilarity::getVectorSearchSharedBoundLimit() const
{
    /// Only the PDX kernels consume a pruning bound (USearch has no such API, and HNSW would not profit from it). A
    /// post-filter (WHERE or PREWHERE) drops candidates after the search, so the global k-th distance is not a valid
    /// bound then: the rows of another granule that pass the filter may be above it. The remaining conditions (no
    /// FINAL, no patch parts, no lightweight deletes, the setting) are checked by the executor, which owns the state.
    if (!parameters || !isPdxMethod(method) || alwaysUnknownOrTrue() || !parameters->return_distances || parameters->additional_filters_present)
        return 0;
    return getIndexLimit();
}

bool MergeTreeIndexConditionVectorSimilarity::supportsVectorSearchRowPrefilter() const
{
    /// Both PDX cores search a given set of rows of the granule (cwida/PDX through its predicate evaluator, `pdx_bond`
    /// through `filteredSearch`). USearch has no such API, so HNSW keeps skipping the index when the primary key
    /// narrowed the marks of a part.
    return parameters && isPdxMethod(method) && !alwaysUnknownOrTrue() && pdx_prefilter_by_primary_key;
}

NearestNeighbours MergeTreeIndexConditionVectorSimilarity::calculateApproximateNearestNeighbors(MergeTreeIndexGranulePtr granule_, [[maybe_unused]] const VectorSearchGranuleContext & context) const
{
    if (!parameters)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Expected vector_search_parameters to be set");

    const auto granule = std::dynamic_pointer_cast<MergeTreeIndexGranuleVectorSimilarity>(granule_);
    if (granule == nullptr)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "Granule has the wrong type");

    checkVectorIsSane(
        parameters->reference_vector.data(), parameters->reference_vector.size(),
        granule->scalar_kind, ErrorCodes::INCORRECT_QUERY, "reference vector in the SELECT query");

    const size_t limit = getIndexLimit();

    NearestNeighbours result;
    if (method == VectorSimilarityMethod::HNSW)
    {
        const USearchIndexWithSerializationPtr index = granule->hnsw_index;

        if (!index)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "HNSW index is not initialized");

        if (parameters->reference_vector.size() != index->dimensions())
            throw Exception(ErrorCodes::INCORRECT_QUERY, "The dimension of the reference vector in the query ({}) does not match the dimension in the index ({})",
                parameters->reference_vector.size(), index->dimensions());

        /// We want to run the search with the user-provided value for setting hnsw_candidate_list_size_for_search (aka. expansion_search).
        /// The way to do this in USearch is to call index_dense_gt::change_expansion_search. Unfortunately, this introduces a need to
        /// synchronize index access, see https://github.com/unum-cloud/usearch/issues/500. As a workaround, we extended USearch' search method
        /// to accept a custom expansion_add setting. The config value is only used on the fly, i.e. not persisted in the index.
        auto search_result = index->search(parameters->reference_vector.data(), limit, USearchIndex::any_thread(), false, expansion_search);
        if (!search_result)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Could not search in vector similarity index. Error: {}", search_result.error.release());

        result.rows.resize(search_result.size());
        if (parameters->return_distances)
        {
            result.distances = std::vector<float>(search_result.size());
            search_result.dump_to(result.rows.data(), result.distances.value().data());
        }
        else
        {
            search_result.dump_to(result.rows.data());
        }

        ProfileEvents::increment(ProfileEvents::USearchSearchCount);
        ProfileEvents::increment(ProfileEvents::USearchSearchVisitedMembers, search_result.visited_members);
        ProfileEvents::increment(ProfileEvents::USearchSearchComputedDistances, search_result.computed_distances);
    }
    else
    {
#if USE_PDX
        if (!granule->pdx_index)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "PDX index is not initialized");

        if (parameters->reference_vector.size() != granule->pdx_index->dimensions())
            throw Exception(ErrorCodes::INCORRECT_QUERY, "The dimension of the reference vector in the query ({}) does not match the dimension in the index ({})",
                parameters->reference_vector.size(), granule->pdx_index->dimensions());

        if (!pdx_query)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "The reference vector was not prepared for the PDX search");

        if (context.shared_bound && context.shared_bound->k != limit)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "The shared pruning bound was created for {} neighbours but the index is asked for {}", context.shared_bound->k, limit);

        /// The kernels are chosen when the granule is loaded into the cache (setting `vector_search_pdx_kernels` of
        /// that query); a cached granule keeps them. The granule is searched with its own kernels, the mismatch is only
        /// reported: the results are the same up to rounding, only the timing differs.
        if (method == VectorSimilarityMethod::PDX && granule->pdx_index->kernelVariant() != pdx_kernels)
        {
            ProfileEvents::increment(ProfileEvents::PDXSearchKernelVariantMismatch);
            if (!granule->pdx_kernel_variant_mismatch_logged.exchange(true))
                LOG_WARNING(
                    granule->logger,
                    "A granule of the vector similarity index {} was loaded with the {} pdx kernels but the query asks for the {} ones "
                    "(setting vector_search_pdx_kernels); the cached granule is searched with its own kernels. "
                    "Run SYSTEM DROP VECTOR SIMILARITY INDEX CACHE to reload the granules with the requested kernels.",
                    backQuote(granule->index_name),
                    toString(granule->pdx_index->kernelVariant()),
                    toString(pdx_kernels));
        }

        PdxSearchRequest request{
            .query = *pdx_query,
            .k = limit,
            .n_probe = pdx_n_probe,
            .passing_row_ids = context.passing_row_ids,
            .shared_bound = context.shared_bound};
        PdxSearchStats stats;
        result = granule->pdx_index->search(request, stats);
        if (!parameters->return_distances)
            result.distances.reset();

        ProfileEvents::increment(ProfileEvents::PDXSearchCount);
        if (request.passing_row_ids)
            ProfileEvents::increment(ProfileEvents::PDXSearchFilteredCount);
        if (stats.shared_bound_seeded)
            ProfileEvents::increment(ProfileEvents::VectorSearchSharedBoundSeededGranules);
        if (stats.shared_bound_tightened)
            ProfileEvents::increment(ProfileEvents::VectorSearchSharedBoundTightenings);
        /// Flat granules (a single cluster) are counted apart, so that the cluster counters describe the IVF granules
        /// only and `PDXSearchClustersProbed / PDXSearchClustersTotal` is the probed fraction of the IVF indexes.
        if (stats.flat)
        {
            ProfileEvents::increment(ProfileEvents::PDXSearchFlatGranules);
        }
        else
        {
            ProfileEvents::increment(ProfileEvents::PDXSearchClustersTotal, stats.clusters_total);
            ProfileEvents::increment(ProfileEvents::PDXSearchClustersProbed, stats.clusters_probed);
            ProfileEvents::increment(ProfileEvents::PDXSearchVectorsInProbedClusters, stats.vectors_in_probed_clusters);
        }
        /// Only the `pdx_bond` core reports these two.
        ProfileEvents::increment(ProfileEvents::PDXSearchScannedValues, stats.scanned_values);
        ProfileEvents::increment(ProfileEvents::PDXSearchPrunedVectors, stats.pruned_vectors);
#else
        throw Exception(ErrorCodes::NOT_IMPLEMENTED, "PDX support is not compiled");
#endif
    }

    ProfileEvents::increment(ProfileEvents::VectorSearchCandidatesReturned, result.rows.size());
    return result;
}

MergeTreeIndexVectorSimilarity::MergeTreeIndexVectorSimilarity(
    StorageMetadataPtr metadata_snapshot_,
    const IndexDescription & index_,
    VectorSimilarityMethod method_,
    UInt64 dimensions_,
    unum::usearch::metric_kind_t metric_kind_,
    unum::usearch::scalar_kind_t scalar_kind_,
    UsearchHnswParams usearch_hnsw_params_,
    const PdxIndexParams & pdx_params_)
    : IMergeTreeIndex(std::move(metadata_snapshot_), index_)
    , method(method_)
    , dimensions(dimensions_)
    , metric_kind(metric_kind_)
    , scalar_kind(scalar_kind_)
    , usearch_hnsw_params(usearch_hnsw_params_)
    , pdx_params(pdx_params_)
{
}

MergeTreeIndexGranulePtr MergeTreeIndexVectorSimilarity::createIndexGranule() const
{
    return std::make_shared<MergeTreeIndexGranuleVectorSimilarity>(index.name, method, metric_kind, scalar_kind, usearch_hnsw_params, pdx_params);
}

MergeTreeIndexAggregatorPtr MergeTreeIndexVectorSimilarity::createIndexAggregator() const
{
    return std::make_shared<MergeTreeIndexAggregatorVectorSimilarity>(index.name, index.sample_block, method, dimensions, metric_kind, scalar_kind, usearch_hnsw_params, pdx_params);
}

MergeTreeIndexConditionPtr MergeTreeIndexVectorSimilarity::createIndexCondition(const ActionsDAG::Node * /*predicate*/, ContextPtr /*context*/) const
{
    throw Exception(ErrorCodes::NOT_IMPLEMENTED, "Function not supported for vector similarity index");
}

MergeTreeIndexConditionPtr MergeTreeIndexVectorSimilarity::createIndexCondition(const ActionsDAG::Node * /*predicate*/, ContextPtr context, const std::optional<VectorSearchParameters> & parameters) const
{
    const String & index_column = index.column_names[0];
    return std::make_shared<MergeTreeIndexConditionVectorSimilarity>(parameters, index_column, method, metric_kind, pdx_params, context);
}

MergeTreeIndexPtr vectorSimilarityIndexCreator(StorageMetadataPtr metadata_snapshot, const IndexDescription & index, const MergeTreeSettings & /*settings*/)
{
    FieldVector args = getFieldsFromIndexArgumentsAST(index.arguments);
    auto method = methodFromString(args[0].safeGet<String>());
#if !USE_PDX
    if (isPdxMethod(method))
        throw Exception(ErrorCodes::NOT_IMPLEMENTED, "PDX support is not compiled");
#endif
    UInt64 dimensions = args[2].safeGet<UInt64>();

    /// Default parameters:
    unum::usearch::metric_kind_t metric_kind = distanceFunctionToMetricKind.at(args[1].safeGet<String>());
    unum::usearch::scalar_kind_t scalar_kind = unum::usearch::scalar_kind_t::bf16_k;
    UsearchHnswParams usearch_hnsw_params;
    PdxIndexParams pdx_params;

    /// Optional parameters:
    const bool has_four_args = (args.size() == 4);
    const bool has_six_args = (args.size() == 6);
    if (has_six_args && method == VectorSimilarityMethod::HNSW)
    {
        scalar_kind = quantizationToScalarKind.at(args[3].safeGet<String>());
        usearch_hnsw_params = {.connectivity  = args[4].safeGet<UInt64>(),
                               .expansion_add = args[5].safeGet<UInt64>()};

        /// Special handling for binary quantization:
        if (scalar_kind == unum::usearch::scalar_kind_t::b1x8_k)
            metric_kind = unum::usearch::metric_kind_t::hamming_k;
    }
    else if (has_six_args)
    {
        throw Exception(ErrorCodes::INCORRECT_QUERY, "vector_similarity method '{}' does not accept six arguments", methodToString(method));
    }

    if (isPdxMethod(method))
    {
        /// The validator checked the metric and the range of the dimensions
        pdx_params.dimensions = static_cast<UInt32>(dimensions);
        pdx_params.metric_kind = getPdxMetricKind(metric_kind);
        if (has_four_args)
            pdx_params.n_probe_default = static_cast<UInt32>(std::min<UInt64>(args[3].safeGet<UInt64>(), std::numeric_limits<UInt32>::max()));
#if USE_PDX
        /// The rotation matrix of the `pdx` method is generated once per process; doing it here makes `CREATE` and
        /// `ATTACH` pay for it instead of the first insert or query.
        if (method == VectorSimilarityMethod::PDX)
            PdxPrunerCache::instance().prewarm({.dimensions = pdx_params.dimensions, .seed = pdx_params.rotation_seed, .kind = pdx_params.rotation_kind});
#endif
    }
    else if (has_four_args)
    {
        throw Exception(ErrorCodes::INCORRECT_QUERY, "vector_similarity method '{}' does not accept four arguments", methodToString(method));
    }

    return std::make_shared<MergeTreeIndexVectorSimilarity>(std::move(metadata_snapshot), index, method, dimensions, metric_kind, scalar_kind, usearch_hnsw_params, pdx_params);
}

void vectorSimilarityIndexValidator(const IndexDescription & index, bool /* attach */, const MergeTreeSettings & /*settings*/)
{
    FieldVector args = getFieldsFromIndexArgumentsAST(index.arguments);
    const bool has_three_args = (args.size() == 3);
    const bool has_four_args = (args.size() == 4);
    const bool has_six_args = (args.size() == 6);

    /// Check number and type of arguments
    if (!has_three_args && !has_four_args && !has_six_args)
        throw Exception(ErrorCodes::INCORRECT_QUERY, "Vector similarity index must have three arguments, four arguments (method 'pdx') or six arguments (method 'hnsw')");
    if (args[0].getType() != Field::Types::String)
        throw Exception(ErrorCodes::INCORRECT_QUERY, "First argument of vector similarity index (method) must be of type String");
    if (args[1].getType() != Field::Types::String)
        throw Exception(ErrorCodes::INCORRECT_QUERY, "Second argument of vector similarity index (metric) must be of type String");
    if (args[2].getType() != Field::Types::UInt64)
        throw Exception(ErrorCodes::INCORRECT_QUERY, "Third argument of vector similarity index (dimensions) must be of type UInt64");
    if (has_four_args && args[3].getType() != Field::Types::UInt64)
        throw Exception(ErrorCodes::INCORRECT_QUERY, "Fourth argument of vector similarity index (n_probe) must be of type UInt64");
    if (has_six_args)
    {
        if (args[3].getType() != Field::Types::String)
            throw Exception(ErrorCodes::INCORRECT_QUERY, "Fourth argument of vector similarity index (quantization) must be of type String");
        if (args[4].getType() != Field::Types::UInt64)
            throw Exception(ErrorCodes::INCORRECT_QUERY, "Fifth argument of vector similarity index (hnsw_max_connections_per_layer) must be of type UInt64");
        if (args[5].getType() != Field::Types::UInt64)
            throw Exception(ErrorCodes::INCORRECT_QUERY, "Sixth argument of vector similarity index (hnsw_candidate_list_size_for_construction) must be of type UInt64");
    }

    const auto available_methods = methods();
    const String method_name = args[0].safeGet<String>();

#if !USE_PDX
    if (method_name == "pdx" || method_name == "pdx_bond")
        throw Exception(ErrorCodes::NOT_IMPLEMENTED, "PDX support is not compiled");
#endif

    /// Check that passed arguments are supported
    if (!available_methods.contains(method_name))
        throw Exception(ErrorCodes::INCORRECT_DATA, "First argument (method) of vector similarity index is not supported. Supported methods are: {}", joinByComma(available_methods));
    if (!distanceFunctionToMetricKind.contains(args[1].safeGet<String>()))
        throw Exception(ErrorCodes::INCORRECT_DATA, "Second argument (distance function) of vector similarity index is not supported. Supported distance function are: {}", joinByComma(distanceFunctionToMetricKind));
    if (args[2].safeGet<UInt64>() == 0)
        throw Exception(ErrorCodes::INCORRECT_DATA, "Third argument (dimensions) of vector similarity index must be > 0");

    const auto method = methodFromString(method_name);

    if (isPdxMethod(method))
    {
        if (method == VectorSimilarityMethod::PDX && has_six_args)
            throw Exception(ErrorCodes::INCORRECT_QUERY, "vector_similarity method 'pdx' accepts three or four arguments");
        if (method == VectorSimilarityMethod::PDX_BOND && !has_three_args)
            throw Exception(ErrorCodes::INCORRECT_QUERY, "vector_similarity method 'pdx_bond' accepts exactly three arguments");
        if (has_four_args && args[3].safeGet<UInt64>() == 0)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Fourth argument (n_probe) of vector similarity index must be > 0");

        const auto metric_kind = distanceFunctionToMetricKind.at(args[1].safeGet<String>());
        if (metric_kind != unum::usearch::metric_kind_t::l2sq_k && metric_kind != unum::usearch::metric_kind_t::cos_k)
            throw Exception(ErrorCodes::INCORRECT_DATA, "vector_similarity method '{}' supports only the distance functions L2Distance and cosineDistance", method_name);
        if (args[2].safeGet<UInt64>() > PDX_MAX_DIMENSIONS)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Third argument (dimensions) of vector similarity index must not be greater than {} for method '{}'", PDX_MAX_DIMENSIONS, method_name);
    }
    else if (has_four_args)
    {
        throw Exception(ErrorCodes::INCORRECT_QUERY, "vector_similarity method 'hnsw' accepts three or six arguments");
    }
    else if (has_six_args)
    {
        if (!quantizationToScalarKind.contains(args[3].safeGet<String>()))
            throw Exception(ErrorCodes::INCORRECT_DATA, "Fourth argument (quantization) of vector similarity index is not supported. Supported quantizations are: {}", joinByComma(quantizationToScalarKind));

        /// More checks for binary quantization
        if (quantizationToScalarKind.at(args[3].safeGet<String>()) == unum::usearch::scalar_kind_t::b1x8_k)
        {
            if (distanceFunctionToMetricKind.at(args[1].safeGet<String>()) != unum::usearch::metric_kind_t::cos_k)
                throw Exception(ErrorCodes::INCORRECT_DATA, "Binary quantization in vector similarity index can only be used with the cosine distance as distance function");
            if (args[2].safeGet<UInt64>() % 8 != 0)
                throw Exception(ErrorCodes::INCORRECT_DATA, "Binary quantization in vector similarity index requires that the dimension is a multiple of 8");
        }

        /// Call Usearch's own parameter validation method for HNSW-specific parameters
        UInt64 connectivity = args[4].safeGet<UInt64>();
        UInt64 expansion_add = args[5].safeGet<UInt64>();
        UInt64 expansion_search = default_expansion_search;
        unum::usearch::index_dense_config_t config(connectivity, expansion_add, expansion_search);
        if (auto error = config.validate(); error)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Invalid parameters passed to vector similarity index. Error: {}", error.release());

        if (connectivity > max_hnsw_max_connections_per_layer)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Fifth argument (hnsw_max_connections_per_layer) of vector similarity index must not be greater than {}", max_hnsw_max_connections_per_layer);
        if (expansion_add > max_hnsw_candidate_list_size_for_construction)
            throw Exception(ErrorCodes::INCORRECT_DATA, "Sixth argument (hnsw_candidate_list_size_for_construction) of vector similarity index must not be greater than {}", max_hnsw_candidate_list_size_for_construction);
    }

    /// Check that the index is created on a single column
    if (index.column_names.size() != 1 || index.data_types.size() != 1)
        throw Exception(ErrorCodes::INCORRECT_NUMBER_OF_COLUMNS, "Vector similarity index must be created on a single column");

    /// Check that the data type is Array(Float32|Float64|BFloat16)
    DataTypePtr data_type = index.sample_block.getDataTypes()[0];
    const auto * data_type_array = typeid_cast<const DataTypeArray *>(data_type.get());
    if (!data_type_array)
        throw Exception(ErrorCodes::ILLEGAL_COLUMN, "Vector similarity index can only be created on columns of type Array(Float32|Float64|BFloat16)");
    TypeIndex nested_type_index = data_type_array->getNestedType()->getTypeId();
    WhichDataType which(nested_type_index);
    if (!which.isNativeFloat() && !which.isBFloat16())
        throw Exception(ErrorCodes::ILLEGAL_COLUMN, "Vector similarity index can only be created on columns of type Array(Float32|Float64|BFloat16)");
}

}

#endif
