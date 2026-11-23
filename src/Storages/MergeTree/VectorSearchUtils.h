#pragma once
#include <Core/Types.h>
#include <Common/VectorWithMemoryTracking.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <span>
#include <vector>

namespace DB
{

/// A vehicle to transport elements of the SELECT query into the vector similarity index.
struct VectorSearchParameters
{
    /// Elements of the SELECT query
    String column;
    String distance_function;
    size_t limit;
    VectorWithMemoryTracking<Float64> reference_vector;

    /// Other metadata
    bool additional_filters_present; /// SELECT contains a WHERE or PREWHERE clause
    bool return_distances;
};

using OptionalVectorSearchParameters = std::optional<VectorSearchParameters>;

struct NearestNeighbours
{
    std::vector<UInt64> rows;
    std::optional<std::vector<float>> distances;
};

/// The pruning bound shared by all granules and parts of one query with a PDX vector similarity index (methods `pdx`
/// and `pdx_bond`): the k-th best distance seen so far, where k is the number of neighbours the condition asks every
/// granule for (the `LIMIT` after `vector_search_index_fetch_multiplier`).
///
/// Correctness: the bound is the k-th smallest distance of a subset of all vectors, so it is never below the k-th
/// smallest distance of the whole query, and it never rises. A granule that discards the vectors above the bound keeps
/// every vector of the global top-k, hence the union of the granule results still contains the global top-k and the
/// final `ORDER BY ... LIMIT` sees the same result as without the bound. A stale (larger) value read by another thread
/// only prunes less, so a relaxed atomic is enough for the readers; `merge` takes the mutex.
///
/// The units are those of `NearestNeighbours::distances` as the granule search returns them (squared L2 for
/// `L2Distance`, the cosine distance for `cosineDistance`); a kernel that works in other units converts on injection.
///
/// One object lives per index analysis (`MergeTreeDataSelectExecutor::filterPartsByPrimaryKeyAndSkipIndexes`) and is
/// handed to the granule searches through `VectorSearchGranuleContext`; the condition objects and the cached granules
/// stay stateless. The enable conditions are checked there, see the setting `vector_search_pdx_shared_pruning_bound`.
struct VectorSearchPruningState
{
    explicit VectorSearchPruningState(size_t k_) : k(k_) { }

    const size_t k;
    std::atomic<float> bound{std::numeric_limits<float>::infinity()};
    /// For the `ProfileEvents`: how many merges lowered the bound, how many granule searches started with a finite one.
    std::atomic<UInt64> tightenings{0};
    std::atomic<UInt64> seeded_granules{0};

    [[nodiscard]] float load() const { return bound.load(std::memory_order_relaxed); }

    /// Merges the distances a granule returned and publishes the new k-th best distance if it is lower than the
    /// current bound. Returns whether the bound was lowered.
    bool merge(std::span<const float> distances)
    {
        if (k == 0)
            return false;

        std::lock_guard lock(mutex);
        for (float distance : distances)
        {
            if (std::isnan(distance))
                continue;
            if (heap.size() < k)
            {
                heap.push_back(distance);
                std::push_heap(heap.begin(), heap.end());
            }
            else if (distance < heap.front())
            {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = distance;
                std::push_heap(heap.begin(), heap.end());
            }
        }

        if (heap.size() < k)
            return false;

        const float new_bound = heap.front();
        if (!(new_bound < bound.load(std::memory_order_relaxed)))
            return false;
        bound.store(new_bound, std::memory_order_relaxed);
        tightenings.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

private:
    std::mutex mutex;
    /// Max-heap of the k smallest distances merged so far. Only distances are needed, not the rows.
    std::vector<float> heap;
};

using VectorSearchPruningStatePtr = std::shared_ptr<VectorSearchPruningState>;

/// Per-query inputs of one granule search of a vector similarity index, besides the granule itself.
struct VectorSearchGranuleContext
{
    /// The bound shared by the granules of the query, nullptr when it is disabled (see `VectorSearchPruningState`).
    VectorSearchPruningState * shared_bound = nullptr;
    /// Row ids (positions in the granule) the search is restricted to (a pre-filter), nullptr for all rows.
    const std::vector<size_t> * passing_row_ids = nullptr;
};

}
