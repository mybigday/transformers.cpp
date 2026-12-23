#pragma once

#include <cstddef>
#include <cstdint>

namespace transformers::math {

// stored = real / scale + zero_point, rounded to the nearest number that T has. These exist for 8 and 16 bits, with and without a sign.
template <typename T> void quantize(const float * x, size_t n, float scale, float zero_point, T * out);
template <typename T> void dequantize(const T * x, size_t n, float scale, float zero_point, float * out);

void float_to_half(const float * x, size_t n, uint16_t * out); // rounds to even

} // namespace transformers::math
