#pragma once

#include "config.h"

#if USE_PDX

#include <base/types.h>
#include <Common/CacheBase.h>
#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#include <array>
#include <compare>
#include <cstddef>
#include <memory>

namespace PDX
{
class ADSamplingPruner;
}

namespace DB
{

/// Values of the ADSampling rotation matrix at fixed positions: Q[r_i][c_i] with r_i = i * d / 16 and
/// c_i = (r_i + d / 2) % d (row-major d x d). Persisted in the granules of the `pdx` method and compared at load time
/// with the matrix regenerated from the seed. The QR of Eigen differs between SIMD levels and CPUs only at the ulp
/// level (about 1e-6), while a different Gaussian stream (another `-ffp-contract` mode, another libm) gives a
/// completely different matrix (about 1e-1), so the tolerance of 1e-4 separates the two cases.
constexpr size_t PDX_ROTATION_FINGERPRINT_SIZE = 16;
constexpr float PDX_ROTATION_FINGERPRINT_TOLERANCE = 1e-4f;
using PdxRotationFingerprint = std::array<float, PDX_ROTATION_FINGERPRINT_SIZE>;

/// Process-wide cache of the ADSampling pruners of the `pdx` method.
///
/// A pruner owns the rotation matrix (dimensions x dimensions floats) generated from a seed by a Gaussian stream and a
/// Householder QR, which takes from 0.1 s (1536 dimensions) to about 3 s (4096). The matrix depends only on the key, so one
/// pruner per key is shared between the granules and queries of the process. The size of the cache is limited by the server
/// setting `vector_similarity_index_pdx_rotation_cache_size`; granules keep their pruner alive after an eviction.
///
/// This translation unit must be compiled without `-ffp-contract=fast`: a fused multiply-add in the Gaussian sampler
/// changes the rejection decisions of the stream and thus the whole matrix for large dimensions.
class PdxPrunerCache
{
public:
    struct Key
    {
        UInt32 dimensions = 0;
        UInt32 seed = 0;
        PdxRotationKind kind = PdxRotationKind::DenseSeeded;

        friend auto operator<=>(const Key &, const Key &) = default;
    };

    struct KeyHash
    {
        size_t operator()(const Key & key) const;
    };

    using PrunerPtr = std::shared_ptr<PDX::ADSamplingPruner>;

    static PdxPrunerCache & instance();

    explicit PdxPrunerCache(size_t max_size_in_bytes);

    /// Returns the pruner of `key`; concurrent requests for a missing key generate it once. The generation is charged to the
    /// memory tracker of the caller. Throws `BAD_ARGUMENTS` for keys the `pdx` method does not support.
    PrunerPtr getOrCreate(const Key & key);

    /// Number of pruners in the cache.
    [[nodiscard]] size_t size() const;

    static PdxRotationFingerprint fingerprint(const PDX::ADSamplingPruner & pruner);

    /// Whether every element of the fingerprint of `pruner` is within `tolerance` of `expected`.
    static bool fingerprintMatches(
        const PDX::ADSamplingPruner & pruner, const PdxRotationFingerprint & expected, float tolerance = PDX_ROTATION_FINGERPRINT_TOLERANCE);

private:
    struct Entry
    {
        PrunerPtr pruner;
        size_t size_in_bytes = 0;
    };

    struct EntryWeight
    {
        size_t operator()(const Entry & entry) const { return entry.size_in_bytes; }
    };

    CacheBase<Key, Entry, KeyHash, EntryWeight> cache;
};

}

#endif
