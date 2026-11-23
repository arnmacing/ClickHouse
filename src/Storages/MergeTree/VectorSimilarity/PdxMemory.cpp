#include <Storages/MergeTree/VectorSimilarity/PdxMemory.h>

#if USE_PDX

#include <new>

namespace DB
{

void * PdxMemoryAllocator::Allocate(size_t bytes)
{
    if (bytes == 0)
        return ::operator new[](0);
    return allocator.alloc(bytes);
}

void PdxMemoryAllocator::Free(void * ptr, size_t bytes)
{
    if (bytes == 0)
    {
        ::operator delete[](ptr);
        return;
    }
    allocator.free(ptr, bytes);
}

PDX::MemoryAllocator & getPdxMemoryAllocator()
{
    static PdxMemoryAllocator instance;
    return instance;
}

}

#endif
