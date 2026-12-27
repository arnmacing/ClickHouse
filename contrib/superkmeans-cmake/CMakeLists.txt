set(SKMEANS_PROJECT_DIR "${ClickHouse_SOURCE_DIR}/contrib/superkmeans")

# Header-only k-means used by cwida/PDX to build the IVF partitioning of a granule.
add_library(_superkmeans INTERFACE)

# SuperKMeans unconditionally includes <cpuinfo.h> (superkmeans/common.h) and "ruy/ruy.h"
# (superkmeans/distance_computers/gemms.h) for the u8 x u8 GEMM of its 8-bit quantizers, although ClickHouse only
# uses the f32 path, on which `U8Gemm` is never called. Vendoring pytorch/cpuinfo and google/ruy (two more
# submodules with their own build systems) for code that is never executed is not worth it, and the upstream
# headers cannot be patched without a fork. Instead `stubs/` provides minimal `cpuinfo.h` and `ruy/ruy.h` with
# the handful of declarations SuperKMeans references: `cpuinfo_has_x86_amx_int8` reports "no AMX" and the ruy
# entry points abort if ever reached. The stub directory is listed before the real include directory so that the
# lookup resolves to the stubs.
# Bug in the hierarchical k-means: `SplitClusters` moves points from large to empty clusters in `cluster_sizes` only, not in
# `assignments`, but `Train` then uses the sizes as offsets and buffer sizes for the assigned points. As soon as a mesocluster
# is empty (e.g. many identical vectors) this reads and writes out of bounds. Until it is fixed upstream, use a copy of the
# header that counts the sizes from the assignments.
set(SKMEANS_PATCHED_DIR "${CMAKE_CURRENT_BINARY_DIR}/patched")
set(SKMEANS_HIERARCHICAL_HEADER "superkmeans/hierarchical_superkmeans.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SKMEANS_PROJECT_DIR}/include/${SKMEANS_HIERARCHICAL_HEADER}")
file(READ "${SKMEANS_PROJECT_DIR}/include/${SKMEANS_HIERARCHICAL_HEADER}" SKMEANS_HEADER_CONTENT)
set(SKMEANS_PATCH_ANCHOR "            mesoclusters_sizes.assign(")
set(SKMEANS_PATCH "            std::fill_n(this->cluster_sizes.get(), n_mesoclusters, 0);
            for (size_t i = 0; i < this->n_samples; ++i) {
                ++this->cluster_sizes[this->assignments[i]];
            }
")
string(REPLACE "${SKMEANS_PATCH_ANCHOR}" "${SKMEANS_PATCH}${SKMEANS_PATCH_ANCHOR}" SKMEANS_PATCHED_CONTENT "${SKMEANS_HEADER_CONTENT}")
if (SKMEANS_PATCHED_CONTENT STREQUAL SKMEANS_HEADER_CONTENT)
    message(FATAL_ERROR "Cannot patch ${SKMEANS_HIERARCHICAL_HEADER}: check whether the bug is fixed upstream")
endif ()
file(CONFIGURE OUTPUT "${SKMEANS_PATCHED_DIR}/${SKMEANS_HIERARCHICAL_HEADER}" CONTENT "${SKMEANS_PATCHED_CONTENT}" @ONLY)

target_include_directories(_superkmeans SYSTEM INTERFACE
    "${SKMEANS_PATCHED_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/stubs"
    "${SKMEANS_PROJECT_DIR}/include")

target_link_libraries(_superkmeans INTERFACE _eigen _numkong)

# GEMM through Eigen on every platform (upstream defaults to Apple Accelerate on macOS, which is not linked here).
# No SKMEANS_EXECUTOR_* definition: the default executor is `skmeans::SerialExecutor` (no ForkUnion, no OpenMP).
# No HAS_FFTW: the ADSampling rotation is always the dense matrix, never the DCT variant.
target_compile_definitions(_superkmeans INTERFACE SKMEANS_GEMM_EIGEN=1)

add_library(ch_contrib::superkmeans ALIAS _superkmeans)
