set(NUMKONG_PROJECT_DIR "${ClickHouse_SOURCE_DIR}/contrib/numkong")

# NumKong (the successor of SimSIMD) is used header-only: with NK_DYNAMIC_DISPATCH=0 every `nk_*` entry point is
# an inline function compiled for the ISA level of the including translation unit; there is no dispatch table
# and no `c/numkong.c` to compile. cwida/PDX needs only the f16 casts of `numkong/cast.h`, SuperKMeans the u8/u4
# GEMM kernels (unused on the f32 path).
add_library(_numkong INTERFACE)
target_include_directories(_numkong SYSTEM INTERFACE "${NUMKONG_PROJECT_DIR}/include")
target_compile_definitions(_numkong INTERFACE NK_DYNAMIC_DISPATCH=0)

# The ISA targets are derived from the compiler's feature macros in `include/numkong/types.h`. Scalable vectors
# (SVE/SME) are disabled explicitly, like SIMSIMD_TARGET_SVE in contrib/SimSIMD-cmake: LLVM's MemorySanitizer
# cannot instrument scalable vector types, and the SME kernels need the streaming-mode ABI that ClickHouse does
# not build for.
target_compile_definitions(_numkong INTERFACE
    NK_TARGET_SVE=0 NK_TARGET_SVESDOT=0 NK_TARGET_SVEHALF=0 NK_TARGET_SVEBFDOT=0 NK_TARGET_SVE2=0 NK_TARGET_SVE2P1=0
    NK_TARGET_SME=0 NK_TARGET_SME2=0 NK_TARGET_SME2P1=0 NK_TARGET_SMEF64=0 NK_TARGET_SMEBI32=0 NK_TARGET_SMEHALF=0
    NK_TARGET_SMEBF16=0 NK_TARGET_SMELUT2=0 NK_TARGET_SMEFA64=0)
if (ARCH_AMD64)
    # AMX tiles need a per-process permission request from the kernel before use; never enabled implicitly.
    target_compile_definitions(_numkong INTERFACE NK_TARGET_SAPPHIREAMX=0 NK_TARGET_GRANITEAMX=0)
endif ()

add_library(ch_contrib::numkong ALIAS _numkong)
