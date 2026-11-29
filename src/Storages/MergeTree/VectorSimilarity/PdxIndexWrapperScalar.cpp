#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapper.h>

#if USE_PDX

/// The scalar kernel variant of the `pdx` method (`PdxKernelVariant::Scalar`, setting `vector_search_pdx_kernels`): a
/// second instance of cwida/PDX in namespace `PDX_scalar`, searched with the scalar distance computers of the library and
/// compiled without auto-vectorization (`src/CMakeLists.txt`: `-fno-vectorize -fno-slp-vectorize` and a forced vector
/// width of 1 for the loops the library marks with `#pragma clang loop vectorize(enable)`, the shadow include directory
/// `contrib/pdx-cmake/scalar`). Only the search path lives here (`PdxIndexWrapperImpl.inc`); granules are
/// built and queries prepared by `PdxIndexWrapper.cpp`.
///
/// The renaming is done with a macro around the library includes, not with `-DPDX=PDX_scalar` on the command line: the
/// token `PDX` also names the enumerator `VectorSimilarityMethod::PDX` and the forward declaration
/// `PDX::ADSamplingPruner` of `PdxPrunerCache.h`, which must keep their meaning in this unit.

#include <Storages/MergeTree/VectorSimilarity/PdxPrunerCache.h>
#include <Storages/MergeTree/VectorSimilarity/PdxStreams.h>
#include <base/defines.h>
#include <Common/Allocator.h>
#include <Common/CurrentMetrics.h>
#include <Common/Exception.h>
#include <Common/MemoryTrackerBlockerInThread.h>
#include <IO/ReadBuffer.h>
#include <IO/ReadHelpers.h>
#include <IO/WriteBuffer.h>
#include <IO/WriteHelpers.h>

#include <fmt/ranges.h>

#include <algorithm>
#include <cmath>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

/// The dependencies of the library are included before the renaming, so that they keep their own namespaces and are
/// shared with the first instance (their include guards skip them below). These are all the headers the library
/// includes from them.
#include <Eigen/Dense>
#include <numkong/cast.h>
#include <superkmeans/allocator.h>
#include <superkmeans/common.h>
#include <superkmeans/executor.h>
#include <superkmeans/hierarchical_superkmeans.h>
#include <superkmeans/two_means.h>

/// The bare token `PDX` occurs in the headers of the library only as `namespace PDX`, `PDX::` and inside string
/// literals (which the preprocessor does not touch), so the macro renames every entity of the library and nothing else.
#define PDX PDX_scalar
#include <pdx/indexes/flat.hpp>
#include <pdx/indexes/ivf_tree.hpp>
#include <pdx/indexes/ivf_vanilla.hpp>
#include <pdx/ivf_searcher.hpp>
#include <pdx/pruners/adsampling.hpp>
#undef PDX

namespace DB
{
/// Also declared by `PdxIndexWrapperImpl.inc`; repeated here for the style check, which looks per file.
namespace ErrorCodes
{
    extern const int BAD_ARGUMENTS;
    extern const int LOGICAL_ERROR;
}
}

#define PDX_NS PDX_scalar
#define PDX_WRAPPER_KERNEL_VARIANT PdxKernelVariant::Scalar
#include <Storages/MergeTree/VectorSimilarity/PdxIndexWrapperImpl.inc>

namespace CurrentMetrics
{
    extern const Metric VectorSimilarityIndexPdxPrunerCacheBytes;
}

namespace DB
{

namespace
{

/// The pruners of this library instance, one per key of `PdxPrunerCache`: a `PDX_scalar::ADSamplingPruner` built from
/// the rotation matrix of the shared `PDX::ADSamplingPruner` through the constructor that takes an external matrix
/// (`ADSamplingPruner(num_dimensions, matrix, matrix_rows, allocator)`, which copies it). The pruning ratios are
/// recomputed from the same default aggressiveness, so the pruner is equivalent to the shared one. The copy costs
/// dimensions^2 floats per key (9.4 MiB for 1536 dimensions), is never evicted like the shared one and is accounted by
/// the same metric. The creation is a memcpy, so it runs under the mutex.
class ScalarPrunerCache
{
public:
    static ScalarPrunerCache & instance()
    {
        static ScalarPrunerCache cache;
        return cache;
    }

    std::shared_ptr<PDX_scalar::ADSamplingPruner> getOrCreate(const PdxPrunerCache::Key & key, const PdxPrunerCache::PrunerPtr & shared_pruner)
    {
        std::lock_guard lock(mutex);
        auto it = entries.find(key);
        if (it != entries.end())
            return it->second;

        const PdxRotationMatrixView matrix = PdxPrunerCache::rotationMatrix(*shared_pruner);
        if (matrix.dimensions != key.dimensions)
            throw Exception(ErrorCodes::LOGICAL_ERROR, "The shared ADSampling pruner has {} dimensions, the key {}", matrix.dimensions, key.dimensions);

        /// Allocated by the default allocator of the library, outside the memory tracker of the query that happens to
        /// create it: the pruner is shared by the whole process.
        MemoryTrackerBlockerInThread blocker;
        auto pruner = pdxCall(ErrorCodes::BAD_ARGUMENTS, "ADSamplingPruner", [&]
        {
            return std::make_shared<PDX_scalar::ADSamplingPruner>(key.dimensions, matrix.data, matrix.rows, /*allocator=*/nullptr);
        });
        CurrentMetrics::add(CurrentMetrics::VectorSimilarityIndexPdxPrunerCacheBytes, pruner->GetAllocatedSizeInBytes());
        entries.emplace(key, pruner);
        return pruner;
    }

private:
    std::mutex mutex;
    std::unordered_map<PdxPrunerCache::Key, std::shared_ptr<PDX_scalar::ADSamplingPruner>, PdxPrunerCache::KeyHash> entries TSA_GUARDED_BY(mutex);
};

std::shared_ptr<PDX_scalar::ADSamplingPruner> getKernelPruner(const PdxIndexParams & params, const PdxPrunerCache::PrunerPtr & shared_pruner)
{
    return ScalarPrunerCache::instance().getOrCreate(
        {.dimensions = params.dimensions, .seed = params.rotation_seed, .kind = params.rotation_kind}, shared_pruner);
}

}

PdxGranuleIndexPtr loadCwidaGranuleIndexScalar(const PdxIndexParams & params, ReadBuffer & in)
{
    return loadCwidaGranuleIndexImpl(params, in);
}

}

#endif
