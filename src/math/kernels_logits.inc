// Part of kernels.inc. The compiler makes SIMD code of the loops over kLanes numbers.

constexpr size_t kLanes = 32;
constexpr float  kLowest = -87.0f; // exp() of less is not a normal number; it counts as 0

static inline float float_of(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// The polynomial of expf in Cephes. For d <= 0; NaN stays NaN.
static inline float exp_of(float d) {
    const float x = d < kLowest ? kLowest : d;
    // Adding 1.5 * 2^23 rounds to a whole number, which is then in the low bits.
    const float shifted = x * 1.44269504088896341f + 12582912.0f, n = shifted - 12582912.0f;
    const float r       = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    float       y       = 1.9875691500e-4f;
    y                   = y * r + 1.3981999507e-3f;
    y                   = y * r + 8.3334519073e-3f;
    y                   = y * r + 4.1665795894e-2f;
    y                   = y * r + 1.6666665459e-1f;
    y                   = y * r + 5.0000001201e-1f;
    y                   = y * r * r + r + 1.0f;
    uint32_t bits;
    std::memcpy(&bits, &shifted, 4);
    const float power = float_of((bits + 127) << 23);
    return d < kLowest ? 0.0f : y * power;
}

static float max(const float * x, size_t n) {
    float high[kLanes];
    for (size_t l = 0; l < kLanes; ++l) high[l] = -std::numeric_limits<float>::infinity();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        for (size_t l = 0; l < kLanes; ++l) high[l] = x[i + l] > high[l] ? x[i + l] : high[l];
    }
    for (; i < n; ++i) high[0] = x[i] > high[0] ? x[i] : high[0];
    for (size_t l = 1; l < kLanes; ++l) high[0] = high[l] > high[0] ? high[l] : high[0];
    return high[0];
}

static size_t argmax(const float * x, size_t n) {
    const float high = max(x, n);
    size_t      i    = 0;
    for (; i + kLanes <= n; i += kLanes) {
        int32_t any = 0;
        for (size_t l = 0; l < kLanes; ++l) any |= x[i + l] == high;
        if (any) break;
    }
    for (; i < n; ++i) {
        if (x[i] == high) return i;
    }
    return 0;
}

static void divide(float * x, size_t n, float by) {
    for (size_t i = 0; i < n; ++i) x[i] /= by;
}

static void mass(const float * x, size_t n, float high, double * blocks) {
    for (size_t at = 0; at < n; at += kBlock) {
        const size_t count = n - at < kBlock ? n - at : kBlock;
        float        sum[kLanes] = {};
        size_t       i           = 0;
        for (; i + kLanes <= count; i += kLanes) {
            for (size_t l = 0; l < kLanes; ++l) sum[l] += exp_of(x[at + i + l] - high);
        }
        double total = 0;
        for (; i < count; ++i) total += static_cast<double>(exp_of(x[at + i] - high));
        for (size_t l = 0; l < kLanes; ++l) total += static_cast<double>(sum[l]);
        blocks[at / kBlock] = total;
    }
}

static double moment(const float * x, size_t n, float high) {
    double total = 0;
    for (size_t at = 0; at < n; at += kBlock) {
        const size_t count = n - at < kBlock ? n - at : kBlock;
        float        sum[kLanes] = {};
        size_t       i           = 0;
        for (; i + kLanes <= count; i += kLanes) {
            for (size_t l = 0; l < kLanes; ++l) {
                const float d = x[at + i + l] - high, c = d < kLowest ? kLowest : d;
                sum[l] += exp_of(d) * c;
            }
        }
        for (; i < count; ++i) {
            const float d = x[at + i] - high, c = d < kLowest ? kLowest : d;
            sum[0] += exp_of(d) * c;
        }
        for (size_t l = 0; l < kLanes; ++l) total += static_cast<double>(sum[l]);
    }
    return total;
}

static size_t at_least(const float * x, size_t n, float threshold, uint32_t * out) {
    size_t found = 0, i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        // Most groups have none, so look at a group first.
        int32_t any = 0;
        for (size_t l = 0; l < kLanes; ++l) any |= x[i + l] >= threshold ? -1 : 0;
        if (!any) continue;
        for (size_t l = 0; l < kLanes; ++l) {
            out[found] = static_cast<uint32_t>(i + l);
            found += x[i + l] >= threshold;
        }
    }
    for (; i < n; ++i) {
        if (x[i] >= threshold) out[found++] = static_cast<uint32_t>(i);
    }
    return found;
}

static void half_to_float(const uint16_t * in, size_t n, float * out) {
    // Shifts exponent and mantissa into place and corrects the exponent by a multiplication, which also makes
    // normal numbers of subnormal ones.
    const float scale = float_of(0x77800000u); // 2^112
    for (size_t i = 0; i < n; ++i) {
        const uint32_t h = in[i], sign = (h & 0x8000u) << 16, rest = (h & 0x7fffu) << 13;
        const float    f = float_of(rest) * scale;
        uint32_t       bits;
        std::memcpy(&bits, &f, 4);
        const uint32_t special = rest | 0x7f800000u; // infinity and NaN
        out[i]                 = float_of(sign | (rest >= 0x0f800000u ? special : bits));
    }
}
