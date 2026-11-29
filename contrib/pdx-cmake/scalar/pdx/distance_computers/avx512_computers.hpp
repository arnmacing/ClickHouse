#pragma once

// Shadow of the SIMD distance computers of cwida/PDX for the scalar translation unit of ClickHouse
// (src/Storages/MergeTree/VectorSimilarity/PdxIndexWrapperScalar.cpp). The library selects its kernels in
// pdx/distance_computers/base_computers.hpp by the predefined macros __ARM_NEON / __AVX2__ / __AVX512F__, which
// cannot be undefined safely (they also guard <arm_neon.h> / <immintrin.h> and other libraries of the same TU).
// Instead, the directory contrib/pdx-cmake/scalar is put on the -I path of that TU only, so this file is found
// before the SIMD computer of the submodule and makes `SIMDComputer` an alias of the scalar computer. The
// unmodified base_computers.hpp then builds every `DistanceComputer` on the scalar kernels. The submodule is
// not changed. The other two SIMD headers of this directory are identical copies, one per macro branch.
#include "pdx/distance_computers/scalar_computers.hpp"

namespace PDX {

template <DistanceMetric alpha, Quantization Q>
using SIMDComputer = ScalarComputer<alpha, Q>;

} // namespace PDX
