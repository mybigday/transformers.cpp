#pragma once

#include <cstddef>
#include <cstdint>

namespace transformers::math {

// One row of a matrix in blocks of `block` numbers, as MatMulNBits has them with 8 bits: x = (out - 128) * scale. Each block has
// its own scale. The last block is filled up with zeros.
void quantize_blocks(const float * x, size_t n, size_t block, uint8_t * out, float * scales);

} // namespace transformers::math
