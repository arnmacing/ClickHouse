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

/// Fingerprints of the rotation matrices of seed 42, generated on 2026-11-23 by a standalone program over the same
/// headers (contrib/pdx, contrib/superkmeans, contrib/eigen, contrib/numkong) with Homebrew clang 22.1.3 on arm64,
/// `-std=c++17 -O2 -ffp-contract=off`, the definitions of contrib/superkmeans-cmake and contrib/numkong-cmake
/// (see research_S3/journal_ws_c5_2026-11-23.md). Any build whose Gaussian stream differs from this one (another
/// `-ffp-contract` mode, another libm or libc++ `std::normal_distribution`) produces completely different values;
/// SIMD and CPU differences of the QR stay at the ulp level and pass the tolerance.
const std::array<FingerprintFixture, 4> fixtures{{
    {128, {0.0975320116f, 0.238620877f, 0.0445627533f, -0.00330524519f, -0.112158813f, 0.0579928532f, -0.0912641585f, -0.030302763f,
           -0.099779956f, 0.0909612626f, 0.0105069578f, -0.0238295402f, -0.123812914f, -0.0768545046f, 0.10101597f, 0.0110472888f}},
    {768, {-0.00502572022f, 0.0706551746f, 0.0560052767f, -0.0759833381f, 0.0255939886f, -0.00884994492f, 0.00251744827f, -0.0159224644f,
           0.018453395f, 0.000265236944f, -0.0206608102f, 0.0689943507f, 0.0660705417f, 0.0102922916f, -0.0256996714f, -0.0108736288f}},
    {1536, {0.0163460616f, -0.0174730271f, -0.012265211f, 0.0243306886f, 0.0250760764f, -0.00557571417f, 0.00596680259f, 0.00460488582f,
            0.00376111292f, -0.0367477462f, -0.0297361854f, 0.0439688489f, 0.00504900236f, 0.0297045428f, -0.0287586972f, -0.0437904745f}},
    {4096, {0.0247988179f, -0.0126829604f, 0.0117208855f, 0.00480447197f, -0.0307260454f, 0.00393804163f, 0.0118821152f, -0.0165432412f,
            -0.0169813633f, -0.0200107414f, -0.00548305502f, -0.0122386217f, 0.0222721789f, -0.000666924869f, 0.0029011257f, -0.0118761174f}},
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

TEST(PdxPrunerCache, PrewarmPopulatesTheCache)
{
    auto & cache = PdxPrunerCache::instance();
    const size_t size_before = cache.size();
    cache.prewarm(makeKey(32, 1234));
    EXPECT_EQ(cache.size(), size_before + 1);
    cache.prewarm(makeKey(32, 1234));
    EXPECT_EQ(cache.size(), size_before + 1);
    EXPECT_NE(cache.getOrCreate(makeKey(32, 1234)), nullptr);
}

TEST(PdxPrunerCache, InvalidKeyThrows)
{
    auto & cache = PdxPrunerCache::instance();
    const size_t size_before = cache.size();
    EXPECT_THROW(cache.getOrCreate(makeKey(0)), DB::Exception);
    EXPECT_THROW(cache.getOrCreate(makeKey(DB::PDX_MAX_DIMENSIONS + 1)), DB::Exception);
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
