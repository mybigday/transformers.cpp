#include "math/block_quantize.h"

#include <algorithm>
#include <cmath>

namespace transformers::math {

void quantize_blocks(const float * x, size_t n, size_t block, uint8_t * out, float * scales) {
    for (size_t begin = 0; begin < n; begin += block) {
        const size_t count = std::min(block, n - begin);
        float        most  = 0;
        for (size_t i = 0; i < count; ++i) most = std::max(most, std::fabs(x[begin + i]));
        const float scale = most / 127;
        const float times = scale > 0 ? 1 / scale : 0;
        for (size_t i = 0; i < count; ++i) out[begin + i] = static_cast<uint8_t>(std::lrint(std::clamp(x[begin + i] * times, -127.0f, 127.0f)) + 128);
        std::fill(out + begin + count, out + begin + block, static_cast<uint8_t>(128));
        *scales++ = scale > 0 ? scale : 1;
    }
}

} // namespace transformers::math
