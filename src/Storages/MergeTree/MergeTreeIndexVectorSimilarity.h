#pragma once

#include "config.h"

#if USE_USEARCH

#include <Storages/MergeTree/MergeTreeIndices.h>
#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>
#include <Common/Logger.h>
#include <Common/VectorWithMemoryTracking.h>
#include <optional>
#include <vector>

#include <usearch/index_dense.hpp>

namespace DB
{

class ReadBuffer;
class WriteBuffer;

/// Defaults for HNSW parameters. Instead of using the default parameters provided by USearch (default_connectivity(),
/// default_expansion_add(), default_expansion_search()), we experimentally came up with our own default parameters. They provide better
/// trade-offs with regards to index construction time, search precision and queries-per-second (speed).
static constexpr size_t default_connectivity = 32;
static constexpr size_t default_expansion_add = 128;
static constexpr size_t default_expansion_search = 256;

/// Parameters for HNSW index construction.
struct UsearchHnswParams
{
    size_t connectivity = default_connectivity;
    size_t expansion_add = default_expansion_add;
};

using USearchIndex = unum::usearch::index_dense_t;

class USearchIndexWithSerialization : public USearchIndex
{
    using Base = USearchIndex;

public:
    USearchIndexWithSerialization(
        size_t dimensions,
        unum::usearch::metric_kind_t metric_kind,
        unum::usearch::scalar_kind_t scalar_kind,
        UsearchHnswParams usearch_hnsw_params);

    void serialize(WriteBuffer & ostr) const;
    void deserialize(ReadBuffer & istr);

    struct Statistics
    {
        size_t max_level;
        size_t connectivity;
        size_t size;                /// number of indexed vectors
        size_t capacity;            /// reserved number of indexed vectors
        size_t memory_usage;        /// byte size (not exact)
        size_t bytes_per_vector;
        size_t scalar_words;
        size_t nodes;
        size_t edges;
        size_t max_edges;

        std::vector<USearchIndex::stats_t> level_stats; /// for debugging, excluded from getStatistics()

        [[nodiscard]] String toString() const;
    };

    Statistics getStatistics() const;

    size_t memoryUsageBytes() const;
};

using USearchIndexWithSerializationPtr = std::shared_ptr<USearchIndexWithSerialization>;


/// A granule holds either an HNSW index (method `hnsw`) or a PDX granule index (methods `pdx` and `pdx_bond`, see
/// `IPdxGranuleIndex`). The PDX members exist in every build; they stay empty without `USE_PDX`.
struct MergeTreeIndexGranuleVectorSimilarity final : public IMergeTreeIndexGranule
{
    MergeTreeIndexGranuleVectorSimilarity(
        const String & index_name_,
        VectorSimilarityMethod method_,
        unum::usearch::metric_kind_t metric_kind_,
        unum::usearch::scalar_kind_t scalar_kind_,
        UsearchHnswParams usearch_hnsw_params_,
        const PdxIndexParams & pdx_params_);

    MergeTreeIndexGranuleVectorSimilarity(
        const String & index_name_,
        VectorSimilarityMethod method_,
        unum::usearch::metric_kind_t metric_kind_,
        unum::usearch::scalar_kind_t scalar_kind_,
        UsearchHnswParams usearch_hnsw_params_,
        const PdxIndexParams & pdx_params_,
        USearchIndexWithSerializationPtr hnsw_index_,
        PdxGranuleIndexPtr pdx_index_);

    ~MergeTreeIndexGranuleVectorSimilarity() override = default;

    void serializeBinary(WriteBuffer & ostr) const override;
    void deserializeBinary(ReadBuffer & istr, MergeTreeIndexVersion version) override;

    [[nodiscard]] bool empty() const override;

    [[nodiscard]] size_t memoryUsageBytes() const override;

    const String index_name;
    const VectorSimilarityMethod method;
    const unum::usearch::metric_kind_t metric_kind;
    const unum::usearch::scalar_kind_t scalar_kind;
    const UsearchHnswParams usearch_hnsw_params;
    const PdxIndexParams pdx_params;
    USearchIndexWithSerializationPtr hnsw_index;
    PdxGranuleIndexPtr pdx_index;

    LoggerPtr logger = getLogger("VectorSimilarityIndex");

private:
    /// The version of the persistence format. Increment whenever you change the format.
    /// Version 1: HNSW only, no method tag. Version 2: the intermediate format of the PDX prototype (rejected).
    /// Version 3: `UInt64 version, UInt8 method, UInt64 dimensions, payload of the method`, written for the PDX methods.
    /// Note: USearch prefixes the serialized data with its own version header. We can't rely on that because 1. the index in ClickHouse
    /// is (at least in theory) agnostic of specific vector search libraries, and 2. additional data (e.g. the number of dimensions)
    /// outside USearch exists which we should version separately.
    static constexpr UInt64 FILE_FORMAT_VERSION_HNSW = 1;
    static constexpr UInt64 FILE_FORMAT_VERSION = 3;
};


struct MergeTreeIndexAggregatorVectorSimilarity final : IMergeTreeIndexAggregator
{
    MergeTreeIndexAggregatorVectorSimilarity(
        const String & index_name_,
        const Block & index_sample_block,
        VectorSimilarityMethod method_,
        UInt64 dimensions_,
        unum::usearch::metric_kind_t metric_kind_,
        unum::usearch::scalar_kind_t scalar_kind_,
        UsearchHnswParams usearch_hnsw_params_,
        const PdxIndexParams & pdx_params_);

    ~MergeTreeIndexAggregatorVectorSimilarity() override = default;

    [[nodiscard]] bool empty() const override;
    MergeTreeIndexGranulePtr getGranuleAndReset() override;
    void update(const Block & block, size_t * pos, size_t limit) override;

    const String index_name;
    const Block index_sample_block;
    const VectorSimilarityMethod method;
    const UInt64 dimensions;
    const unum::usearch::metric_kind_t metric_kind;
    const unum::usearch::scalar_kind_t scalar_kind;
    const UsearchHnswParams usearch_hnsw_params;
    const PdxIndexParams pdx_params;
    USearchIndexWithSerializationPtr hnsw_index;
    /// The PDX methods build the granule index from all its vectors at once in `getGranuleAndReset`, so the vectors are
    /// accumulated here (row-major, `pdx_rows` x `dimensions` floats).
    VectorWithMemoryTracking<float> pdx_embeddings;
    size_t pdx_rows = 0;
};


class MergeTreeIndexConditionVectorSimilarity final : public IMergeTreeIndexCondition
{
public:
    explicit MergeTreeIndexConditionVectorSimilarity(
        const std::optional<VectorSearchParameters> & parameters_,
        const String & index_column_,
        VectorSimilarityMethod method_,
        unum::usearch::metric_kind_t metric_kind_,
        const PdxIndexParams & pdx_params_,
        ContextPtr context);

    ~MergeTreeIndexConditionVectorSimilarity() override = default;

    [[nodiscard]] bool alwaysUnknownOrTrue() const override;
    [[nodiscard]] bool mayBeTrueOnGranule(MergeTreeIndexGranulePtr granule, const UpdatePartialDisjunctionResultFn & update_partial_disjunction_result_fn) const override;
    [[nodiscard]] NearestNeighbours calculateApproximateNearestNeighbors(MergeTreeIndexGranulePtr granule, const VectorSearchGranuleContext & context) const override;
    [[nodiscard]] size_t getVectorSearchSharedBoundLimit() const override;
    [[nodiscard]] bool supportsVectorSearchRowPrefilter() const override;
    [[nodiscard]] std::string getDescription() const override { return ""; }

private:
    /// The number of neighbours asked from every granule: the LIMIT of the query, multiplied by
    /// `vector_search_index_fetch_multiplier` (and capped) when the candidates are filtered or re-ranked afterwards.
    [[nodiscard]] size_t getIndexLimit() const;

    std::optional<VectorSearchParameters> parameters;
    const String index_column;
    const VectorSimilarityMethod method;
    const unum::usearch::metric_kind_t metric_kind;
    const PdxIndexParams pdx_params;
    const size_t expansion_search;
    const float index_fetch_multiplier;
    const size_t max_limit;
    const bool is_rescoring;
    /// Setting `vector_search_pdx_n_probe`, 0: from the index definition.
    const UInt32 pdx_n_probe;
    /// Setting `vector_search_pdx_prefilter_by_primary_key`.
    const bool pdx_prefilter_by_primary_key;
    /// The reference vector transformed for the PDX methods, prepared once per query in the constructor (the condition
    /// is shared between the granules and stays const). Empty if the index does not apply to the query.
    std::optional<PdxPreparedQuery> pdx_query;
};


class MergeTreeIndexVectorSimilarity : public IMergeTreeIndex
{
public:
    MergeTreeIndexVectorSimilarity(
        StorageMetadataPtr metadata_snapshot_,
        const IndexDescription & index_,
        VectorSimilarityMethod method_,
        UInt64 dimensions_,
        unum::usearch::metric_kind_t metric_kind_,
        unum::usearch::scalar_kind_t scalar_kind_,
        UsearchHnswParams usearch_hnsw_params_,
        const PdxIndexParams & pdx_params_);

    ~MergeTreeIndexVectorSimilarity() override = default;

    [[nodiscard]] MergeTreeIndexGranulePtr createIndexGranule() const override;
    [[nodiscard]] MergeTreeIndexAggregatorPtr createIndexAggregator() const override;
    MergeTreeIndexConditionPtr createIndexCondition(const ActionsDAG::Node * predicate, ContextPtr context) const override;
    MergeTreeIndexConditionPtr createIndexCondition(const ActionsDAG::Node * predicate, ContextPtr context, const std::optional<VectorSearchParameters> & parameters) const override;
    [[nodiscard]] bool isVectorSimilarityIndex() const override { return true; }

private:
    const VectorSimilarityMethod method;
    const UInt64 dimensions;
    const unum::usearch::metric_kind_t metric_kind;
    const unum::usearch::scalar_kind_t scalar_kind;
    const UsearchHnswParams usearch_hnsw_params;
    const PdxIndexParams pdx_params;
};

}

#endif
