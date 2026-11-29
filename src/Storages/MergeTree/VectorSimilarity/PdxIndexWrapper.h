#pragma once

#include "config.h"

#include <base/types.h>
#include <Storages/MergeTree/VectorSearchUtils.h>

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

/// Type-erased interface of the PDX granule indexes of the vector similarity index (`MergeTreeIndexVectorSimilarity`).
///
/// Two implementations exist behind `IPdxGranuleIndex`:
/// - method `pdx` (cwida/PDX, `PdxIndexWrapper.cpp`): an IVF index (k-means clusters, PDXearch with ADSampling pruning)
///   or a flat index for small granules;
/// - method `pdx_bond` (`PdxBondIndex.cpp`): the in-house core `PDXBond::PDXIndexF32`, a flat PDX layout with the
///   PDX-BOND dimension ordering.
///
/// This header deliberately includes no cwida header, so that `MergeTreeIndexVectorSimilarity.cpp` stays a light
/// translation unit. The type definitions are available without `USE_PDX`; only the factories need the library.

namespace DB
{

class ReadBuffer;
class WriteBuffer;

/// Persisted in the index granules (format version 3), so the values are stable.
enum class VectorSimilarityMethod : UInt8
{
    HNSW = 0,
    PDX = 1,
    PDX_BOND = 2,
};

/// The metrics the PDX methods support. Persisted in the granules.
enum class PdxMetricKind : UInt8
{
    L2SQ = 0,
    COSINE = 1,
};

/// How the ADSampling rotation matrix of the `pdx` method is generated. Persisted in the granules.
enum class PdxRotationKind : UInt8
{
    DenseSeeded = 0, /// dense d x d orthogonal matrix from a seeded Gaussian stream (QR). 1 is reserved for FhtKac.
};

/// Which distance kernels of cwida/PDX a granule of the `pdx` method is searched with (setting
/// `vector_search_pdx_kernels`, chosen when the granule is loaded). `Auto`: the kernels of the build (NEON / AVX2 and
/// auto-vectorized loops, translation unit `PdxIndexWrapper.cpp`, namespace `PDX`); `Scalar`: the scalar kernels of the
/// library compiled without auto-vectorization (`PdxIndexWrapperScalar.cpp`, the same library renamed into namespace
/// `PDX_scalar`). A research switch to separate the effect of SIMD from the effect of pruning on one binary. Indexes are
/// always built with `Auto`; both variants read the same granule format.
enum class PdxKernelVariant : UInt8
{
    Auto = 0,
    Scalar = 1,
};

inline std::string_view toString(PdxKernelVariant variant)
{
    switch (variant)
    {
        case PdxKernelVariant::Auto:
            return "auto";
        case PdxKernelVariant::Scalar:
            return "scalar";
    }
    return "unknown";
}

/// Both PDX cores reject larger vectors.
inline constexpr UInt64 PDX_MAX_DIMENSIONS = 16384;

/// Parameters of a PDX granule index. They come from the index definition and are the same for every granule.
struct PdxIndexParams
{
    UInt32 dimensions = 0;
    PdxMetricKind metric_kind = PdxMetricKind::L2SQ;
    /// Clusters probed per granule by default (method `pdx`). 0: automatic, 5% of the clusters, at least one.
    UInt32 n_probe_default = 0;
    UInt32 rotation_seed = 42;
    PdxRotationKind rotation_kind = PdxRotationKind::DenseSeeded;
};

/// Statistics of one `IPdxGranuleIndex::search`, the source of the `PDXSearch*` profile events.
struct PdxSearchStats
{
    /// The granule holds a single cluster (`pdx` granules with fewer than 2048 vectors, every `pdx_bond` granule):
    /// `n_probe` does not apply and the three cluster counters below are 1, 1 and the number of vectors.
    bool flat = false;
    UInt64 clusters_total = 0;
    UInt64 clusters_probed = 0;
    UInt64 vectors_in_probed_clusters = 0;
    /// Only the `pdx_bond` core reports these two. cwida/PDX has no per-query counters: its `GetNumVectorsAccessed` is
    /// cumulative over the lifetime of the (cached, shared) granule index, so it must not be used.
    UInt64 scanned_values = 0;
    UInt64 pruned_vectors = 0;
    /// The shared pruning bound (`PdxSearchRequest::shared_bound`): whether the search started with a finite bound from
    /// an earlier granule, and whether its own results lowered the bound.
    bool shared_bound_seeded = false;
    bool shared_bound_tightened = false;
};

/// The reference vector of a query in the form the search of a method consumes, prepared once per query by
/// `preparePdxQuery` (for `pdx`: normalized for the cosine metric and rotated with the ADSampling matrix).
struct PdxPreparedQuery
{
    VectorSimilarityMethod method = VectorSimilarityMethod::PDX;
    PdxMetricKind metric_kind = PdxMetricKind::L2SQ;
    std::vector<float> data;
};

struct PdxSearchRequest
{
    const PdxPreparedQuery & query;
    size_t k = 0;
    /// Clusters to probe per granule (method `pdx`), the setting `vector_search_pdx_n_probe`. The resolution order is
    /// request (this field) -> index definition (`PdxIndexParams::n_probe_default`) -> automatic (5% of the clusters of
    /// the granule, at least one); 0 means "not given" at each level. Values of at least the number of clusters probe
    /// all of them (an exact IVF search up to the pruning). Flat granules have one cluster and ignore the value.
    UInt32 n_probe = 0;
    /// Row ids (positions in the granule) the result is restricted to. nullptr: no restriction.
    const std::vector<size_t> * passing_row_ids = nullptr;
    /// The k-th best distance shared by all granules of the query (`VectorSearchUtils.h`), in the units of the
    /// distances `search` returns; `shared_bound->k` equals `k`. The search prunes against it and merges its results
    /// into it. nullptr: every granule prunes against its own k-th best distance only. Ignored together with
    /// `passing_row_ids`: the rows a pre-filter keeps are not the rows the bound describes.
    VectorSearchPruningState * shared_bound = nullptr;
};

/// One granule of the index. Row ids are positions of the vectors in the granule. The distances of `search` are in the
/// units of the distance function of the index: squared L2 for `L2Distance` (the query plan takes the square root,
/// like for HNSW) and the cosine distance for `cosineDistance`.
class IPdxGranuleIndex
{
public:
    virtual ~IPdxGranuleIndex() = default;

    [[nodiscard]] virtual VectorSimilarityMethod method() const = 0;
    [[nodiscard]] virtual UInt32 dimensions() const = 0;
    [[nodiscard]] virtual size_t numVectors() const = 0;
    [[nodiscard]] virtual size_t memoryUsageBytes() const = 0;
    /// The kernels the granule is searched with. Only the `pdx` method has a choice; `pdx_bond` reports `Auto`.
    [[nodiscard]] virtual PdxKernelVariant kernelVariant() const = 0;

    /// Writes the method-specific payload of the granule (see `MergeTreeIndexGranuleVectorSimilarity::serializeBinary`
    /// for the common header). Not const: cwida/PDX compacts its clusters while saving.
    virtual void serialize(WriteBuffer & out) = 0;

    [[nodiscard]] virtual NearestNeighbours search(const PdxSearchRequest & request, PdxSearchStats & stats) const = 0;
};

using PdxGranuleIndexPtr = std::shared_ptr<IPdxGranuleIndex>;

#if USE_PDX

/// Builds the index of a granule from `rows` row-major vectors of `params.dimensions` floats. The vectors are consumed.
PdxGranuleIndexPtr buildPdxGranuleIndex(VectorSimilarityMethod method, const PdxIndexParams & params, std::vector<float> && embeddings, size_t rows);

/// Reads the payload written by `IPdxGranuleIndex::serialize` and leaves `in` right after it. `kernels` selects the
/// implementation of the `pdx` method the granule is searched with (ignored by `pdx_bond`).
PdxGranuleIndexPtr loadPdxGranuleIndex(VectorSimilarityMethod method, const PdxIndexParams & params, ReadBuffer & in, PdxKernelVariant kernels);

PdxPreparedQuery preparePdxQuery(VectorSimilarityMethod method, const PdxIndexParams & params, const std::vector<float> & raw);

/// The `pdx_bond` implementations of the factories above, in `PdxBondIndex.cpp`. The generic factories dispatch to them.
PdxGranuleIndexPtr buildPdxBondGranuleIndex(const PdxIndexParams & params, std::vector<float> && embeddings, size_t rows);
PdxGranuleIndexPtr loadPdxBondGranuleIndex(const PdxIndexParams & params, ReadBuffer & in);
PdxPreparedQuery preparePdxBondQuery(const PdxIndexParams & params, const std::vector<float> & raw);

/// The `pdx` loader of the scalar kernel variant, in `PdxIndexWrapperScalar.cpp` (see `PdxKernelVariant`). The
/// generic loader dispatches to it for `PdxKernelVariant::Scalar`. The build and the query preparation have no scalar
/// variant: the query is rotated once per query by the shared pruner and is consumed by both variants alike.
PdxGranuleIndexPtr loadCwidaGranuleIndexScalar(const PdxIndexParams & params, ReadBuffer & in);

#endif

}
