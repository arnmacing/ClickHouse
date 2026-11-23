#pragma once

#include "config.h"

#if USE_PDX

#include <base/types.h>

#include <cstddef>
#include <vector>

namespace DB
{

/// Builds a cwida/PDX flat index (`PDX::FlatIndex` over an externally owned `PDX::ADSamplingPruner`) from
/// `num_vectors` row-major vectors of `dimensions` floats and returns the row ids of the `k` nearest neighbours
/// of `query` by squared L2 distance, nearest first.
///
/// First stage of the integration: the purpose of this function is to have one `dbms` translation unit that
/// instantiates the library under ClickHouse's compiler flags. The granule-level interface (`IPdxGranuleIndex`)
/// replaces it in the next step.
std::vector<size_t> pdxFlatIndexNearestNeighbours(UInt32 dimensions, const float * vectors, size_t num_vectors, const float * query, size_t k);

}

#endif
