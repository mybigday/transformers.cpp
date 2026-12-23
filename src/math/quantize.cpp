#include "quantize.h"

#include <cstring>
#include <limits>

namespace transformers::math {

template <typename T> void quantize(const float * x, size_t n, float scale, float zero_point, T * out) {
    // The numbers are not negative after `low` is taken away, so that cutting the fraction off rounds down.
    constexpr float low = static_cast<float>(std::numeric_limits<T>::min()), high = static_cast<float>(std::numeric_limits<T>::max());
    const float     offset = zero_point - low + 0.5f, by = scale;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i] / by + offset;
        v       = v > 0 ? v : 0; // NaN too
        v       = v < high - low ? v : high - low;
        out[i]  = static_cast<T>(static_cast<int32_t>(v) + static_cast<int32_t>(low));
    }
}

template <typename T> void dequantize(const T * x, size_t n, float scale, float zero_point, float * out) {
    for (size_t i = 0; i < n; ++i) out[i] = (static_cast<float>(x[i]) - zero_point) * scale;
}

template void quantize(const float *, size_t, float, float, uint8_t *);
template void quantize(const float *, size_t, float, float, int8_t *);
template void quantize(const float *, size_t, float, float, uint16_t *);
template void quantize(const float *, size_t, float, float, int16_t *);
template void dequantize(const uint8_t *, size_t, float, float, float *);
template void dequantize(const int8_t *, size_t, float, float, float *);
template void dequantize(const uint16_t *, size_t, float, float, float *);
template void dequantize(const int16_t *, size_t, float, float, float *);

void float_to_half(const float * x, size_t n, uint16_t * out) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, x + i, 4);
        const uint32_t sign = bits >> 16 & 0x8000, size = bits & 0x7fffffff;
        uint32_t       half;
        if (size > 0x7f800000) {
            half = 0x7e00; // NaN
        } else if (size >= 0x477ff000) {
            half = 0x7c00; // more than the largest number
        } else if (size >= 0x38800000) {
            const uint32_t rest = size & 0x1fff;
            half                = (size - 0x38000000) >> 13;
            half += rest > 0x1000 || (rest == 0x1000 && (half & 1));
        } else { // below the smallest normal number, 2^-14: the steps are 2^-24, which adding 0.5 rounds to
            float v;
            std::memcpy(&v, &size, 4);
            v += 0.5f;
            std::memcpy(&half, &v, 4);
            half -= 0x3f000000;
        }
        out[i] = static_cast<uint16_t>(sign | half);
    }
}

} // namespace transformers::math
