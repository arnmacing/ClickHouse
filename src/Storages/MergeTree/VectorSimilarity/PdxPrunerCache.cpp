#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>

#if USE_PDX

#include <Common/CurrentMetrics.h>
#include <Common/Exception.h>
#include <Common/MemoryTrackerBlockerInThread.h>
#include <Common/PODArray.h>
#include <Common/SipHash.h>
#include <Core/ServerSettings.h>
#include <Interpreters/Context.h>

#include <pcg_random.hpp>

#include <pdx/pruners/adsampling.hpp>

#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace CurrentMetrics
{
    extern const Metric VectorSimilarityIndexPdxPrunerCacheBytes;
    extern const Metric VectorSimilarityIndexPdxPrunerCacheCells;
}

namespace DB
{

namespace ServerSetting
{
    extern const ServerSettingsUInt64 vector_similarity_index_pdx_rotation_cache_size;
}

namespace ErrorCodes
{
    extern const int BAD_ARGUMENTS;
    extern const int LOGICAL_ERROR;
}

namespace
{

/// A dense d x d matrix of a seeded Gaussian stream, orthogonalized by a Householder QR, like `PDX::GenerateRotationMatrix`.
/// That function is inline and also instantiated by units compiled with `-ffp-contract=fast`, so which copy the linker keeps
/// is not defined, while the stream must be the same in every build (see the fingerprint).
PODArray<float> generateRotationMatrix(UInt32 num_dimensions, UInt32 seed)
{
    const size_t num_values = static_cast<size_t>(num_dimensions) * num_dimensions;

    /// Unlike `std::vector`, `PODArray` respects the memory limit of the query.
    PODArray<float> gaussian(num_values);
    Eigen::Map<Eigen::MatrixXf> gaussian_matrix(gaussian.data(), num_dimensions, num_dimensions);
    pcg64_fast generator(seed);
    std::normal_distribution<float> normal_distribution;
    for (Eigen::Index row = 0; row < gaussian_matrix.rows(); ++row)
        for (Eigen::Index column = 0; column < gaussian_matrix.cols(); ++column)
            gaussian_matrix(row, column) = normal_distribution(generator);
    const Eigen::HouseholderQR<Eigen::Ref<Eigen::MatrixXf>> qr(gaussian_matrix);

    PODArray<float> rotation(num_values);
    Eigen::Map<PDX::eigen_matrix_t> rotation_matrix(rotation.data(), num_dimensions, num_dimensions);
    rotation_matrix.setIdentity();
    rotation_matrix.applyOnTheLeft(qr.householderQ());
    return rotation;
}

PdxPrunerCache::PrunerPtr createPruner(const PdxPrunerCache::Key & key)
{
    if (key.dimensions == 0 || key.dimensions > PDX_MAX_ROTATION_DIMENSIONS)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "The pdx index supports dimensions from 1 up to {}, got {}", PDX_MAX_ROTATION_DIMENSIONS, key.dimensions);
    if (key.kind != PdxRotationKind::DenseSeeded)
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "Unsupported rotation kind {} of the pdx index", static_cast<UInt64>(key.kind));

    const PODArray<float> matrix = generateRotationMatrix(key.dimensions, key.seed);

    /// The pruner outlives the query or merge that creates it.
    MemoryTrackerBlockerInThread blocker;
    try
    {
        return std::make_shared<PDX::ADSamplingPruner>(key.dimensions, matrix.data(), key.dimensions, /*allocator=*/nullptr);
    }
    catch (const std::invalid_argument & e)
    {
        throw Exception(ErrorCodes::BAD_ARGUMENTS, "cwida/PDX ADSamplingPruner: {}", e.what());
    }
}

size_t getMaxCacheSize()
{
    const ContextPtr context = Context::getGlobalContextInstance();
    return (context ? context->getServerSettings() : ServerSettings())[ServerSetting::vector_similarity_index_pdx_rotation_cache_size];
}

}

PdxPrunerCache::PdxPrunerCache(size_t max_size_in_bytes)
    : cache(CurrentMetrics::VectorSimilarityIndexPdxPrunerCacheBytes, CurrentMetrics::VectorSimilarityIndexPdxPrunerCacheCells, max_size_in_bytes)
{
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
    static PdxPrunerCache instance(getMaxCacheSize());
    return instance;
}

PdxPrunerCache::PrunerPtr PdxPrunerCache::getOrCreate(const Key & key)
{
    const auto entry = cache.getOrSet(key, [&]
    {
        auto pruner = createPruner(key);
        const size_t size_in_bytes = pruner->GetAllocatedSizeInBytes();
        return std::make_shared<Entry>(std::move(pruner), size_in_bytes);
    }).first;
    return entry->pruner;
}

size_t PdxPrunerCache::size() const
{
    return cache.count();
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
