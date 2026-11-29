set(PDX_PROJECT_DIR "${ClickHouse_SOURCE_DIR}/contrib/pdx")

# cwida/PDX: header-only IVF index in the PDX layout with PDXearch pruning (ADSampling).
add_library(_pdx INTERFACE)
target_include_directories(_pdx SYSTEM INTERFACE "${PDX_PROJECT_DIR}/include")
target_link_libraries(_pdx INTERFACE _superkmeans)

# Shadow headers that replace the SIMD distance computers of the library by its scalar ones. Only the scalar
# translation unit of the vector similarity index (src/Storages/MergeTree/VectorSimilarity/PdxIndexWrapperScalar.cpp)
# puts this directory on its -I path, before the SYSTEM include of the submodule; see the headers for the mechanism.
set(PDX_SCALAR_SHADOW_INCLUDE_DIR "${ClickHouse_SOURCE_DIR}/contrib/pdx-cmake/scalar" CACHE INTERNAL "")

add_library(ch_contrib::pdx ALIAS _pdx)
