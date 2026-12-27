#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace DB
{

/// In Float64: the squares of large and small Float32 values overflow and underflow in Float32.
inline double getPdxSquaredNorm(const float * vector, size_t dimensions)
{
    double result = 0.0;
    for (size_t i = 0; i < dimensions; ++i)
        result += static_cast<double>(vector[i]) * static_cast<double>(vector[i]);
    return result;
}

/// The factor that scales the vector to unit length. A zero vector stays zero.
inline double getPdxInverseNorm(const float * vector, size_t dimensions)
{
    const double squared_norm = getPdxSquaredNorm(vector, dimensions);
    return squared_norm > 0.0 ? 1.0 / std::sqrt(squared_norm) : 1.0;
}

/// Squared L2 distances between vectors within this limit are finite in Float32: ||a - b||^2 <= 4 * max(||a||^2, ||b||^2).
inline constexpr double PDX_MAX_SQUARED_NORM = static_cast<double>(std::numeric_limits<float>::max()) / 16;

}
