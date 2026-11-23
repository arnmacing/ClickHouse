set(EIGEN_PROJECT_DIR "${ClickHouse_SOURCE_DIR}/contrib/eigen")

# Header-only. Used by SuperKMeans (GEMM inside k-means) and by cwida/PDX (Householder QR for the ADSampling
# rotation matrix, SAQ quantizer).
add_library(_eigen INTERFACE)
target_include_directories(_eigen SYSTEM INTERFACE "${EIGEN_PROJECT_DIR}")
target_compile_definitions(_eigen INTERFACE
    # Only the MPL2-licensed parts of Eigen; the LGPL-licensed modules must never be instantiated.
    EIGEN_MPL2_ONLY
    # No OpenMP: parallelism is ClickHouse's business.
    EIGEN_DONT_PARALLELIZE
    # The default limit (128 KiB) of on-stack temporaries is too large for ClickHouse's deep call stacks.
    EIGEN_STACK_ALLOCATION_LIMIT=65536)

add_library(ch_contrib::eigen ALIAS _eigen)
