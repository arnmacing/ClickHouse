#pragma once

#include "config.h"

#if USE_PDX

#include <base/defines.h>
#include <base/types.h>
#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#include <array>
#include <compare>
#include <cstddef>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>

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

/// The rotation matrix of a pruner as raw floats: row-major, `rows` x `dimensions`, owned by the pruner (which the
/// cache never evicts). For the translation unit that holds the second instance of the library
/// (`PdxIndexWrapperScalar.cpp`, namespace `PDX_scalar`): it cannot use a `PDX::ADSamplingPruner` and copies the matrix
/// into a pruner of its own namespace through the constructor that takes an external matrix.
struct PdxRotationMatrixView
{
    const float * data = nullptr;
    UInt32 rows = 0;
    UInt32 dimensions = 0;
};

/// Process-wide cache of the ADSampling pruners of the `pdx` method.
///
/// A pruner owns the rotation matrix (dimensions x dimensions floats, 9.4 MiB for 1536 dimensions) generated from a
/// seed by a Gaussian stream and a Householder QR, which takes from 0.1 s (1536 dimensions) to several seconds (4096).
/// The matrix depends only on (dimensions, seed, kind), so one pruner per key is shared between all granules of all
/// parts and tables and between the queries of the process. Entries are never evicted: the number of distinct keys is
/// the number of distinct index definitions.
///
/// Concurrent requests for a missing key run the generation once: the first caller publishes a `std::shared_future`
/// and the others wait on it. A failed generation (the stored exception is rethrown to every waiter) removes the entry,
/// so a later call retries.
///
/// The pruner and its matrix are allocated by the default allocator of the library, outside the memory tracker of the
/// query or the merge that created them (the pruner outlives both). The metric
/// `VectorSimilarityIndexPdxPrunerCacheBytes` accounts for the matrices instead, and `IPdxGranuleIndex::memoryUsageBytes`
/// does not include them.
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

    /// Returns the pruner of `key`, generating it if the cache does not have it yet. Throws `BAD_ARGUMENTS` for keys
    /// the `pdx` method does not support.
    PrunerPtr getOrCreate(const Key & key);

    /// Generates the pruner of `key` if the cache does not have it yet, so that the index creation (`CREATE`, `ATTACH`)
    /// pays the QR once instead of the first insert or query. Synchronous.
    void prewarm(const Key & key);

    /// Number of pruners in the cache.
    [[nodiscard]] size_t size() const;

    static PdxRotationFingerprint fingerprint(const PDX::ADSamplingPruner & pruner);

    static PdxRotationMatrixView rotationMatrix(const PDX::ADSamplingPruner & pruner);

    /// Whether every element of the fingerprint of `pruner` is within `tolerance` of `expected`.
    static bool fingerprintMatches(
        const PDX::ADSamplingPruner & pruner, const PdxRotationFingerprint & expected, float tolerance = PDX_ROTATION_FINGERPRINT_TOLERANCE);

private:
    PdxPrunerCache() = default;

    mutable std::mutex mutex;
    std::unordered_map<Key, std::shared_future<PrunerPtr>, KeyHash> entries TSA_GUARDED_BY(mutex);
};

}

#endif
