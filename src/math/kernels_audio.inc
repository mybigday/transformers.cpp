// Part of kernels.inc.

constexpr size_t W = LANES;

#if (defined(__GNUC__) || defined(__clang__)) && !defined(TFCPP_MATH_PLAIN)
typedef float V __attribute__((vector_size(W * sizeof(float))));
static inline V vmax(V a, V b) { return a > b ? a : b; }
static inline V vmin(V a, V b) { return a < b ? a : b; }
#else
struct V {
    float v[W];
};
#define TFCPP_MATH_OP(op) \
    static inline V operator op(V a, V b) { \
        for (size_t i = 0; i < W; ++i) a.v[i] = a.v[i] op b.v[i]; \
        return a; \
    } \
    static inline V operator op(V a, float b) { \
        for (size_t i = 0; i < W; ++i) a.v[i] = a.v[i] op b; \
        return a; \
    }
TFCPP_MATH_OP(+)
TFCPP_MATH_OP(-)
TFCPP_MATH_OP(*)
#undef TFCPP_MATH_OP
static inline V vmax(V a, V b) {
    for (size_t i = 0; i < W; ++i) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i];
    return a;
}
static inline V vmin(V a, V b) {
    for (size_t i = 0; i < W; ++i) a.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i];
    return a;
}
#endif

static inline V load(const float * p) {
    V v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
static inline void store(float * p, V v) { std::memcpy(p, &v, sizeof v); }

struct C { // W complex numbers
    V re, im;
};
static inline C    cload(const float * p) { return { load(p), load(p + W) }; }
static inline void cstore(float * p, C c) {
    store(p, c.re);
    store(p + W, c.im);
}
static inline C operator+(C a, C b) { return { a.re + b.re, a.im + b.im }; }
static inline C operator-(C a, C b) { return { a.re - b.re, a.im - b.im }; }
static inline C operator*(C a, float s) { return { a.re * s, a.im * s }; }
static inline C mul(C a, const float * w) { return { a.re * w[0] - a.im * w[1], a.re * w[1] + a.im * w[0] }; }
static inline C minus_i(C a) { return { a.im, a.re * -1.0f }; } // a * -i

template <size_t R> static inline void butterfly(C * a) {
    if constexpr (R == 2) {
        const C b = a[1];
        a[1]      = a[0] - b;
        a[0]      = a[0] + b;
    } else if constexpr (R == 3) {
        const C sum = a[1] + a[2], turned = minus_i(a[1] - a[2]) * 0.866025403784438647f, mid = a[0] - sum * 0.5f;
        a[0] = a[0] + sum;
        a[1] = mid + turned;
        a[2] = mid - turned;
    } else if constexpr (R == 4) {
        const C s02 = a[0] + a[2], d02 = a[0] - a[2], s13 = a[1] + a[3], d13 = minus_i(a[1] - a[3]);
        a[0] = s02 + s13;
        a[1] = d02 + d13;
        a[2] = s02 - s13;
        a[3] = d02 - d13;
    } else {
        constexpr float c1 = 0.309016994374947424f, c2 = -0.809016994374947424f, s1 = 0.951056516295153572f, s2 = 0.587785252292473129f;
        const C         p14 = a[1] + a[4], m14 = a[1] - a[4], p23 = a[2] + a[3], m23 = a[2] - a[3];
        const C         u1 = a[0] + p14 * c1 + p23 * c2, u2 = a[0] + p14 * c2 + p23 * c1;
        const C         v1 = minus_i(m14 * s1 + m23 * s2), v2 = minus_i(m14 * s2 - m23 * s1);
        a[0] = a[0] + p14 + p23;
        a[1] = u1 + v1;
        a[2] = u2 + v2;
        a[3] = u2 - v2;
        a[4] = u1 - v1;
    }
}

// One pass of a Stockham FFT: no reordering is needed at the end.
template <size_t R> static void pass(const FftStage & s, const float * in, float * out) {
    for (size_t g = 0; g < s.groups; ++g) {
        const float * w = s.twiddles + g * (R - 1) * 2;
        for (size_t k = 0; k < s.stride; ++k) {
            C a[R];
            for (size_t r = 0; r < R; ++r) a[r] = cload(in + (k + s.stride * (g + r * s.groups)) * 2 * W);
            butterfly<R>(a);
            float * to = out + (k + s.stride * R * g) * 2 * W;
            cstore(to, a[0]);
            for (size_t r = 1; r < R; ++r) cstore(to + r * s.stride * 2 * W, mul(a[r], w + (r - 1) * 2));
        }
    }
}

// For any radix, i.e. the large prime factors of unusual sizes.
static void pass_any(const FftStage & s, const float * in, float * out) {
    for (size_t g = 0; g < s.groups; ++g) {
        for (size_t k = 0; k < s.stride; ++k) {
            for (size_t q = 0; q < s.radix; ++q) {
                C sum = cload(in + (k + s.stride * g) * 2 * W);
                for (size_t r = 1; r < s.radix; ++r) sum = sum + mul(cload(in + (k + s.stride * (g + r * s.groups)) * 2 * W), s.roots + r * q % s.radix * 2);
                if (q) sum = mul(sum, s.twiddles + (g * (s.radix - 1) + q - 1) * 2);
                cstore(out + (k + s.stride * (s.radix * g + q)) * 2 * W, sum);
            }
        }
    }
}

static void mel(const MelPlan & plan, const float * const * frames, float * out, size_t out_stride, float * scratch) {
    const size_t n = plan.size, bins = n / 2 + 1;
    float *      a = scratch, *b = a + 2 * n * W, *power = b + 2 * n * W;

    // Sample i of all frames side by side. For even sizes, pairs of samples are complex numbers.
    if (plan.split) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t l = 0; l < W; ++l) a[i * W + l] = frames[l][i] * plan.window[i];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            for (size_t l = 0; l < W; ++l) a[2 * i * W + l] = frames[l][i] * plan.window[i];
            for (size_t l = 0; l < W; ++l) a[(2 * i + 1) * W + l] = 0;
        }
    }

    for (size_t i = 0; i < plan.stage_count; ++i) {
        const FftStage & s = plan.stages[i];
        switch (s.radix) {
            case 2: pass<2>(s, a, b); break;
            case 3: pass<3>(s, a, b); break;
            case 4: pass<4>(s, a, b); break;
            case 5: pass<5>(s, a, b); break;
            default: pass_any(s, a, b);
        }
        float * t = a;
        a         = b;
        b         = t;
    }

    if (plan.split) {
        const size_t half = n / 2;
        for (size_t k = 0; k <= half / 2; ++k) {
            const C x = cload(a + k * 2 * W), y = cload(a + (k ? half - k : 0) * 2 * W);
            const C even = { x.re + y.re, x.im - y.im }, odd = mul({ x.im + y.im, y.re - x.re }, plan.split + 2 * k);
            const C p = even + odd, q = even - odd;
            store(power + k * W, (p.re * p.re + p.im * p.im) * 0.25f);
            store(power + (half - k) * W, (q.re * q.re + q.im * q.im) * 0.25f);
        }
    } else {
        for (size_t k = 0; k < bins; ++k) {
            const C x = cload(a + k * 2 * W);
            store(power + k * W, x.re * x.re + x.im * x.im);
        }
    }

    if (plan.magnitude) {
        for (size_t i = 0; i < bins * W; ++i) power[i] = sqrtf(power[i]);
    }

    for (size_t f = 0; f < plan.filter_count; ++f) {
        const FilterView & filter = plan.filters[f];
        V                  sum    = {};
        for (size_t i = 0; i < filter.count; ++i) sum = sum + load(power + (filter.first + i) * W) * filter.weights[i];
        store(out + f * out_stride, sum);
    }
}

// The polynomial is that of logf in Cephes, for numbers from sqrt(1/2) to sqrt(2).
static inline float log_of(float x, float scale) {
    int32_t bits;
    std::memcpy(&bits, &x, 4);
    const int32_t exponent = (bits - 0x3f3504f3) >> 23;
    bits -= exponent * (1 << 23);
    float m;
    std::memcpy(&m, &bits, 4);
    m -= 1;
    const float z = m * m;
    float       y = 7.0376836292e-2f;
    y             = y * m - 1.1514610310e-1f;
    y             = y * m + 1.1676998740e-1f;
    y             = y * m - 1.2420140846e-1f;
    y             = y * m + 1.4249322787e-1f;
    y             = y * m - 1.6668057665e-1f;
    y             = y * m + 2.0000714765e-1f;
    y             = y * m - 2.4999993993e-1f;
    y             = y * m + 3.3333331174e-1f;
    return (m + (y * m * z - 0.5f * z)) * scale + static_cast<float>(exponent) * (0.693147180559945309f * scale);
}

static float log(float * x, size_t n, float floor, float scale) {
    constexpr size_t kBlock = 64;
    float            block[kBlock], largest[W];
    for (size_t l = 0; l < W; ++l) largest[l] = -3.4e38f;
    V top = load(largest);
    for (size_t at = 0; at < n; at += kBlock) {
        const size_t count = n - at < kBlock ? n - at : kBlock;
        for (size_t i = 0; i < count; ++i) block[i] = x[at + i];
        for (size_t i = count; i < kBlock; ++i) block[i] = 0;
        for (size_t i = 0; i < kBlock; ++i) block[i] = log_of(block[i] > floor ? block[i] : floor, scale); // vectorized by the compiler
        for (size_t i = 0; i < kBlock; i += W) top = vmax(top, load(block + i));
        for (size_t i = 0; i < count; ++i) x[at + i] = block[i];
    }
    store(largest, top);
    float out = largest[0];
    for (size_t l = 1; l < W; ++l) out = largest[l] > out ? largest[l] : out;
    return out;
}

static void scale(float * x, size_t n, float floor, float factor, float offset) {
    for (size_t i = 0; i < n; ++i) x[i] = (x[i] > floor ? x[i] : floor) * factor + offset;
}

static void emphasize(const float * x, size_t n, float mean, float factor, float coefficient, float before, float * out) {
    // From the end, so that `out` can be `x`: a block is read before it is written.
    constexpr size_t kBlock = 64;
    float            now[kBlock], last[kBlock];
    size_t           end = n;
    for (; end > kBlock; end -= kBlock) {
        const float *from = x + (end - kBlock), *previous = from - 1;
        for (size_t i = 0; i < kBlock; ++i) now[i] = (from[i] - mean) * factor;
        for (size_t i = 0; i < kBlock; ++i) last[i] = (previous[i] - mean) * factor;
        for (size_t i = 0; i < kBlock; ++i) out[end - kBlock + i] = now[i] - coefficient * last[i];
    }
    for (size_t i = end; i-- > 0;) {
        const float previous = i ? (x[i - 1] - mean) * factor : before;
        out[i]               = (x[i] - mean) * factor - coefficient * previous;
    }
}

static void moments(const float * x, size_t n, double * sum, double * squares) {
    constexpr size_t kBlock = 1024, kSums = 16;
    double           a = 0, b = 0;
    for (size_t at = 0; at < n; at += kBlock) {
        const size_t count = n - at < kBlock ? n - at : kBlock;
        float        s[kSums] = {}, q[kSums] = {};
        size_t       i        = 0;
        for (; i + kSums <= count; i += kSums) {
            for (size_t l = 0; l < kSums; ++l) s[l] += x[at + i + l];
            for (size_t l = 0; l < kSums; ++l) q[l] += x[at + i + l] * x[at + i + l];
        }
        for (; i < count; ++i) {
            s[0] += x[at + i];
            q[0] += x[at + i] * x[at + i];
        }
        for (size_t l = 0; l < kSums; ++l) {
            a += static_cast<double>(s[l]);
            b += static_cast<double>(q[l]);
        }
    }
    *sum     = a;
    *squares = b;
}

static inline void sort(V & a, V & b) {
    const V low = vmin(a, b);
    b           = vmax(a, b);
    a           = low;
}

static void median7(const float * x, size_t n, float * out) {
    for (size_t i = 0; i < n; i += W) {
        const size_t count = n - i < W ? n - i : W;
        V            p[7];
        float        part[W + 6] = {};
        const float * from       = x + i - 3;
        if (count < W) {
            for (size_t k = 0; k < count + 6; ++k) part[k] = from[k];
            from = part;
        }
        for (size_t k = 0; k < 7; ++k) p[k] = load(from + k);
        // The network of N. Devillard for the median of 7.
        sort(p[0], p[5]), sort(p[0], p[3]), sort(p[1], p[6]), sort(p[2], p[4]), sort(p[0], p[1]), sort(p[3], p[5]), sort(p[2], p[6]);
        sort(p[2], p[3]), sort(p[3], p[6]), sort(p[4], p[5]), sort(p[1], p[4]), sort(p[1], p[3]), sort(p[3], p[4]);
        store(part, p[3]);
        for (size_t k = 0; k < count; ++k) out[i + k] = part[k];
    }
}

static float dot(const float * a, const float * b, size_t n) {
    V      sums[4] = {};
    size_t i       = 0;
    for (; i + 4 * W <= n; i += 4 * W) {
        for (size_t k = 0; k < 4; ++k) sums[k] = sums[k] + load(a + i + k * W) * load(b + i + k * W);
    }
    for (; i + W <= n; i += W) sums[0] = sums[0] + load(a + i) * load(b + i);
    float parts[W], out = 0;
    store(parts, (sums[0] + sums[1]) + (sums[2] + sums[3]));
    for (size_t l = 0; l < W; ++l) out += parts[l];
    for (; i < n; ++i) out += a[i] * b[i];
    return out;
}
