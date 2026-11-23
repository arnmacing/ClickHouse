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
target_include_directories(_superkmeans SYSTEM INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/stubs"
    "${SKMEANS_PROJECT_DIR}/include")

target_link_libraries(_superkmeans INTERFACE _eigen _numkong)

# GEMM through Eigen on every platform (upstream defaults to Apple Accelerate on macOS, which is not linked here).
# No SKMEANS_EXECUTOR_* definition: the default executor is `skmeans::SerialExecutor` (no ForkUnion, no OpenMP).
# No HAS_FFTW: the ADSampling rotation is always the dense matrix, never the DCT variant.
target_compile_definitions(_superkmeans INTERFACE SKMEANS_GEMM_EIGEN=1)

add_library(ch_contrib::superkmeans ALIAS _superkmeans)
