#include "config.h"

#if USE_PDX

#include <gtest/gtest.h>

#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>

#include <Common/Exception.h>

#include <pdx/pruners/adsampling.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>

namespace
{

using DB::PdxPrunerCache;
using DB::PdxRotationFingerprint;
using DB::PdxRotationKind;

PdxPrunerCache::Key makeKey(UInt32 dimensions, UInt32 seed = 42)
{
    return {.dimensions = dimensions, .seed = seed, .kind = PdxRotationKind::DenseSeeded};
}

struct FingerprintFixture
{
    UInt32 dimensions;
    PdxRotationFingerprint fingerprint;
};

/// Fingerprints of the rotation matrices of seed 42. A build whose Gaussian stream differs (another `-ffp-contract` mode,
/// another `std::normal_distribution`) produces completely different values, and its granules are not compatible;
/// SIMD and CPU differences of the QR stay at the ulp level and pass the tolerance.
const std::array<FingerprintFixture, 4> fixtures{{
    {128, {-0.0494823679f, -0.122813359f, -0.110298872f, 0.0178062394f, -0.0946855769f, 0.0653962642f, 0.0936934203f, -0.0575715676f,
           0.0133308666f, 0.0592735931f, -0.0591409616f, 0.079306908f, 0.00832975656f, -0.00799100101f, -0.0606229305f, 0.0116202198f}},
    {768, {0.0483292826f, -0.00235461537f, -0.0196189769f, 0.0140938098f, 0.0622874498f, 0.000985851511f, 0.0402376726f, -0.0855086669f,
           -0.012548306f, -0.0580806732f, 0.0385923982f, 0.033486478f, 0.00082778791f, 0.00363397552f, 0.00894464739f, 0.0763849914f}},
    {1536, {-0.0165729541f, -0.0312596112f, 0.0300397817f, -0.00199126336f, 0.0233675539f, 0.0375056416f, -0.0107338279f, -0.0112019517f,
           0.00214410899f, 0.024100475f, -0.0258895587f, -0.0120434053f, -0.0229117684f, -0.00205501704f, 0.00672711758f, 0.0111404611f}},
    {4096, {0.022269519f, 0.0254203267f, -0.0382827558f, -0.00898394175f, 0.0317130983f, 0.00134807965f, 0.00243542437f, 0.0138988681f,
           -0.0272375289f, 0.00485859206f, 0.00389031088f, 0.00128919783f, 0.000816661515f, 0.0214758012f, 0.00626922026f, -0.0167166572f}},
}};

}

TEST(PdxPrunerCache, SameKeyReturnsSamePruner)
{
    auto & cache = PdxPrunerCache::instance();
    const auto first = cache.getOrCreate(makeKey(16));
    const auto second = cache.getOrCreate(makeKey(16));
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first.get(), second.get());
    EXPECT_EQ(first->num_dimensions, 16u);
    EXPECT_EQ(first->GetAllocatedSizeInBytes(), 16u * 16u * sizeof(float));
}

TEST(PdxPrunerCache, DifferentKeysReturnDifferentPruners)
{
    auto & cache = PdxPrunerCache::instance();
    const auto base = cache.getOrCreate(makeKey(16));
    const auto other_dimensions = cache.getOrCreate(makeKey(24));
    const auto other_seed = cache.getOrCreate(makeKey(16, 7));
    EXPECT_NE(base.get(), other_dimensions.get());
    EXPECT_NE(base.get(), other_seed.get());
    EXPECT_NE(other_dimensions.get(), other_seed.get());

    /// Another seed gives another matrix, not only another object.
    EXPECT_FALSE(PdxPrunerCache::fingerprintMatches(*other_seed, PdxPrunerCache::fingerprint(*base)));
    EXPECT_TRUE(PdxPrunerCache::fingerprintMatches(*base, PdxPrunerCache::fingerprint(*base)));
}

TEST(PdxPrunerCache, SizeIsLimited)
{
    /// Room for two matrices of 64 x 64 floats.
    PdxPrunerCache cache(2 * 64 * 64 * sizeof(float));
    const auto evicted = cache.getOrCreate(makeKey(64, 0));
    for (UInt32 seed = 1; seed < 10; ++seed)
        cache.getOrCreate(makeKey(64, seed));
    EXPECT_LE(cache.size(), 2u);
    /// A pruner in use survives the eviction, and a new one for its key is the same matrix.
    EXPECT_TRUE(PdxPrunerCache::fingerprintMatches(*cache.getOrCreate(makeKey(64, 0)), PdxPrunerCache::fingerprint(*evicted)));
}

TEST(PdxPrunerCache, InvalidKeyThrows)
{
    auto & cache = PdxPrunerCache::instance();
    const size_t size_before = cache.size();
    EXPECT_THROW(cache.getOrCreate(makeKey(0)), DB::Exception);
    EXPECT_THROW(cache.getOrCreate(makeKey(DB::PDX_MAX_ROTATION_DIMENSIONS + 1)), DB::Exception);
    /// A failed generation leaves no entry behind.
    EXPECT_EQ(cache.size(), size_before);
}

TEST(PdxPrunerCache, FingerprintMismatchIsDetected)
{
    const auto pruner = PdxPrunerCache::instance().getOrCreate(makeKey(64));
    const PdxRotationFingerprint fingerprint = PdxPrunerCache::fingerprint(*pruner);
    ASSERT_TRUE(PdxPrunerCache::fingerprintMatches(*pruner, fingerprint));

    for (size_t i = 0; i < fingerprint.size(); ++i)
    {
        PdxRotationFingerprint corrupted = fingerprint;
        corrupted[i] = 0.1f;
        /// The elements of an orthogonal 64 x 64 matrix are about 0.125 in magnitude, so a few of them may be within
        /// the tolerance of 0.1 by chance; those positions are skipped.
        if (std::fabs(fingerprint[i] - 0.1f) <= DB::PDX_ROTATION_FINGERPRINT_TOLERANCE)
            continue;
        EXPECT_FALSE(PdxPrunerCache::fingerprintMatches(*pruner, corrupted)) << "position " << i;
    }

    PdxRotationFingerprint shifted = fingerprint;
    shifted[3] += 2e-4f;
    EXPECT_FALSE(PdxPrunerCache::fingerprintMatches(*pruner, shifted));
    EXPECT_TRUE(PdxPrunerCache::fingerprintMatches(*pruner, shifted, /*tolerance=*/1e-3f));

    PdxRotationFingerprint within_tolerance = fingerprint;
    within_tolerance[5] += 5e-5f;
    EXPECT_TRUE(PdxPrunerCache::fingerprintMatches(*pruner, within_tolerance));
}

TEST(PdxPrunerCache, FingerprintMatchesTheReferenceBuild)
{
    for (const auto & fixture : fixtures)
    {
        const auto pruner = PdxPrunerCache::instance().getOrCreate(makeKey(fixture.dimensions));
        const PdxRotationFingerprint actual = PdxPrunerCache::fingerprint(*pruner);
        for (size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(actual[i], fixture.fingerprint[i], DB::PDX_ROTATION_FINGERPRINT_TOLERANCE) << "dimensions " << fixture.dimensions << ", position " << i;
        EXPECT_TRUE(PdxPrunerCache::fingerprintMatches(*pruner, fixture.fingerprint)) << "dimensions " << fixture.dimensions;
    }
}

#endif
