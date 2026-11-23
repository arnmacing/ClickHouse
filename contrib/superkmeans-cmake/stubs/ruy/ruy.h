#pragma once

/// Stub for google/ruy, see ../../CMakeLists.txt for the reason.
/// Only the names used by `skmeans::U8Gemm` (superkmeans/distance_computers/gemms.h) are declared, with the same
/// signatures as in ruy. `ruy::Mul` aborts: ClickHouse uses SuperKMeans only through f32 k-means, where the u8
/// GEMM is never called.

#include <cstdint>
#include <cstdlib>

namespace ruy
{

enum class Order : std::uint8_t
{
    kColMajor,
    kRowMajor
};

class Layout
{
public:
    void set_rows(int) {}
    void set_cols(int) {}
    void set_stride(int) {}
    void set_order(Order) {}
};

template <typename Scalar>
class Matrix
{
public:
    Layout * mutable_layout() { return &layout; }
    void set_data(const Scalar *) {}
    void set_data(Scalar *) {}

private:
    Layout layout;
};

class Context
{
public:
    void set_max_num_threads(int) {}
};

template <typename AccumScalar, typename DstScalar>
struct MulParams
{
};

template <typename LhsScalar, typename RhsScalar, typename AccumScalar, typename DstScalar>
void Mul(
    const Matrix<LhsScalar> &,
    const Matrix<RhsScalar> &,
    const MulParams<AccumScalar, DstScalar> &,
    Context *,
    Matrix<DstScalar> *)
{
    std::abort();
}

}
