#pragma once

#include "config.h"

#if USE_PDX

#include <Common/Allocator.h>

#include <pdx/common.hpp>

namespace DB
{

/// Allocator of the large buffers of cwida/PDX (clusters, centroids, row id mappings). It routes them through
/// `Allocator<false>`, so the memory is accounted in `CurrentMemoryTracker` of the thread that builds or loads the
/// index. Zero-byte requests bypass `Allocator`, which does not expect them.
class PdxMemoryAllocator final : public PDX::MemoryAllocator
{
public:
    void * Allocate(size_t bytes) override;
    void Free(void * ptr, size_t bytes) override;

private:
    Allocator<false> allocator;
};

/// The one instance every PDX index of the process uses (`PDXIndexConfig::allocator` must outlive the indexes).
PDX::MemoryAllocator & getPdxMemoryAllocator();

}

#endif
