#pragma once

/// Stub for pytorch/cpuinfo, see ../CMakeLists.txt for the reason.
/// SuperKMeans calls exactly these two functions (`skmeans::DetectAMX` in superkmeans/common.h) to choose
/// between NumKong and ruy for its u8 GEMM. Reporting "no AMX" keeps that choice away from kernels ClickHouse
/// never builds; the u8 GEMM itself is not used on the f32 path.

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline bool cpuinfo_initialize(void) { return true; }
static inline bool cpuinfo_has_x86_amx_int8(void) { return false; }

#ifdef __cplusplus
}
#endif
