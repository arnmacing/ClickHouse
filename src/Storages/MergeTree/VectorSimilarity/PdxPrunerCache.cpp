#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>

#if USE_PDX

#include <Common/CurrentMetrics.h>
#include <Common/Exception.h>
#include <Common/MemoryTrackerBlockerInThread.h>
#include <Common/SipHash.h>

#include <pdx/pruners/adsampling.hpp>

#include <cmath>
#include <exception>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace CurrentMetrics
{
    extern const Metric VectorSimilarityIndexPdxPrunerCacheBytes;
}

namespace DB
{

namespace ErrorCodes
{
    extern const int BAD_ARGUMENTS;
    extern const int LOGICAL_ERROR;
}

namespace
{

/// A copy of `PDX::GenerateRotationMatrix` (pdx/common.hpp, with `fix_signs = false`): a dense d x d matrix of a seeded
/// Gaussian stream, orthogonalized by a Householder QR. The function of the library is an inline function that every
/// unit including the library instantiates, among them the kernel units compiled with `-ffp-contract=fast`
/// (src/CMakeLists.txt), and the linker keeps one of these copies for the whole binary, depending on the link order. It
/// must not be a contracted one: a fused multiply-add changes the rejection decisions of the Gaussian sampler and thus
/// the whole matrix (the fingerprint of the granules would reject every existing index). This copy exists in this unit
/// only, compiled with the global `-ffp-contract=off`, so the stream is the same in every build. The QR of Eigen stays
/// shared; contraction changes it at the ulp level only, within the tolerance of the fingerprint.
void generateRotationMatrix(UInt32 num_dimensions, UInt32 seed, float * out)
{
    std::mt19937 gen(seed);
    Eigen::Map<PDX::eigen_matrix_t> rotation(out, num_dimensions, num_dimensions);
    std::normal_distribution<float> normal_dist;
    for (size_t i = 0; i < num_dimensions; ++i)
        for (size_t j = 0; j < num_dimensions; ++j)
            rotation(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = normal_dist(gen);
    const Eigen::HouseholderQR<Eigen::MatrixXf> qr(rotation);
    rotation = qr.householderQ() * Eigen::MatrixXf::Identity(num_dimensions, num_dimensions);
}

/// Generates the pruner (and its rotation matrix) of `key`. The library allocates the matrix with its default
/// allocator (`allocator = nullptr`): the pruner is shared by the whole process, so it must not be charged to the
/// memory tracker of the query or merge that happens to create it. The blocker also covers the temporaries of the QR.
PdxPrunerCache::PrunerPtr createPruner(const PdxPrunerCache::Key & key)
{
    if (key.dimensions == 0 || key.dimensions > PDX_MAX_DIMENSIONS)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports dimensions from 1 up to {}, got {}", PDX_MAX_DIMENSIONS, key.dimensions);
    if (key.kind != PdxRotationKind::DenseSeeded)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "Unsupported rotation kind {} of the pdx index", static_cast<UInt64>(key.kind));

    MemoryTrackerBlockerInThread blocker;
    try
    {
        /// The pruner copies the matrix (constructor with an external matrix); the constructor from a seed would call
        /// the inline generator of the library, see `generateRotationMatrix`.
        std::vector<float> matrix(static_cast<size_t>(key.dimensions) * key.dimensions);
        generateRotationMatrix(key.dimensions, key.seed, matrix.data());
        auto pruner = std::make_shared<PDX::ADSamplingPruner>(key.dimensions, matrix.data(), key.dimensions, /*allocator=*/nullptr);
        CurrentMetrics::add(CurrentMetrics::VectorSimilarityIndexPdxPrunerCacheBytes, pruner->GetAllocatedSizeInBytes());
        return pruner;
    }
    catch (const std::invalid_argument & e)
    {
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "cwida/PDX ADSamplingPruner: {}", e.what());
    }
}

}

size_t PdxPrunerCache::KeyHash::operator()(const Key & key) const
{
    SipHash hash;
    hash.update(key.dimensions);
    hash.update(key.seed);
    hash.update(static_cast<UInt8>(key.kind));
    return static_cast<size_t>(hash.get64());
}

PdxPrunerCache & PdxPrunerCache::instance()
{
    static PdxPrunerCache cache;
    return cache;
}

PdxPrunerCache::PrunerPtr PdxPrunerCache::getOrCreate(const Key & key)
{
    std::promise<PrunerPtr> promise;
    std::shared_future<PrunerPtr> future;
    bool is_creator = false;

    {
        std::lock_guard lock(mutex);
        auto it = entries.find(key);
        if (it == entries.end())
        {
            future = promise.get_future().share();
            entries.emplace(key, future);
            is_creator = true;
        }
        else
        {
            future = it->second;
        }
    }

    if (is_creator)
    {
        try
        {
            promise.set_value(createPruner(key));
        }
        catch (...)
        {
            {
                /// Only the creator removes its entry, so it is still ours.
                std::lock_guard lock(mutex);
                entries.erase(key);
            }
            promise.set_exception(std::current_exception());
        }
    }

    /// Rethrows the exception of the generation to the creator and to every waiter.
    return future.get();
}

void PdxPrunerCache::prewarm(const Key & key)
{
    getOrCreate(key);
}

size_t PdxPrunerCache::size() const
{
    std::lock_guard lock(mutex);
    return entries.size();
}

PdxRotationFingerprint PdxPrunerCache::fingerprint(const PDX::ADSamplingPruner & pruner)
{
    const auto matrix = pruner.GetMatrix();
    const size_t d = pruner.num_dimensions;
    if (static_cast<size_t>(matrix.rows()) != d || static_cast<size_t>(matrix.cols()) != d)
        throw Exception(ErrorCodes::LOGICAL_ERROR, "The ADSampling rotation matrix is {}x{}, expected {}x{}", matrix.rows(), matrix.cols(), d, d);

    PdxRotationFingerprint result{};
    for (size_t i = 0; i < PDX_ROTATION_FINGERPRINT_SIZE; ++i)
    {
        const size_t row = i * d / PDX_ROTATION_FINGERPRINT_SIZE;
        const size_t column = (row + d / 2) % d;
        result[i] = matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
    }
    return result;
}

PdxRotationMatrixView PdxPrunerCache::rotationMatrix(const PDX::ADSamplingPruner & pruner)
{
    const auto matrix = pruner.GetMatrix();
    return {.data = matrix.data(), .rows = static_cast<UInt32>(matrix.rows()), .dimensions = static_cast<UInt32>(matrix.cols())};
}

bool PdxPrunerCache::fingerprintMatches(const PDX::ADSamplingPruner & pruner, const PdxRotationFingerprint & expected, float tolerance)
{
    const PdxRotationFingerprint actual = fingerprint(pruner);
    for (size_t i = 0; i < PDX_ROTATION_FINGERPRINT_SIZE; ++i)
    {
        /// Written so that a NaN on either side is a mismatch.
        if (!(std::fabs(actual[i] - expected[i]) <= tolerance))
            return false;
    }
    return true;
}

}

#endif
