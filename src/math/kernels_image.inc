// Part of kernels.inc.

constexpr int     kWeightBits = 22; // of whole weights, as Pillow has them
constexpr size_t  kChunk      = 64;

#if (defined(__GNUC__) || defined(__clang__)) && !defined(TFCPP_MATH_PLAIN)
typedef int32_t I __attribute__((vector_size(W * sizeof(int32_t))));
typedef uint8_t B __attribute__((vector_size(W)));
static inline I whole(int32_t v) { return I{} + v; }
static inline I widen(const uint8_t * p) {
    B b;
    std::memcpy(&b, p, W);
    return __builtin_convertvector(b, I);
}
static inline I times(I a, I w) { return a * w; }
static inline I plus(I a, I b) { return a + b; }
static inline void narrow(uint8_t * p, I v) {
    v         = v >> kWeightBits;
    v         = v < 0 ? I{} : v;
    v         = v > 255 ? whole(255) : v;
    const B b = __builtin_convertvector(v, B);
    std::memcpy(p, &b, W);
}
#else
struct I {
    int32_t v[W];
};
static inline I whole(int32_t v) {
    I out;
    for (size_t i = 0; i < W; ++i) out.v[i] = v;
    return out;
}
static inline I widen(const uint8_t * p) {
    I out;
    for (size_t i = 0; i < W; ++i) out.v[i] = p[i];
    return out;
}
static inline I times(I a, I w) {
    for (size_t i = 0; i < W; ++i) a.v[i] = a.v[i] * w.v[i];
    return a;
}
static inline I plus(I a, I b) {
    for (size_t i = 0; i < W; ++i) a.v[i] = a.v[i] + b.v[i];
    return a;
}
static inline void narrow(uint8_t * p, I x) {
    for (size_t i = 0; i < W; ++i) {
        const int32_t v = x.v[i] >> kWeightBits;
        p[i]            = static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
    }
}
#endif

// N * W bytes
template <size_t N> static inline void blend_some(const uint8_t * in, size_t stride, const int32_t * weights, size_t count, uint8_t * out) {
    I sum[N];
    for (size_t j = 0; j < N; ++j) sum[j] = whole(1 << (kWeightBits - 1));
    for (size_t k = 0; k < count; ++k) {
        const I w = whole(weights[k]);
        for (size_t j = 0; j < N; ++j) sum[j] = plus(sum[j], times(widen(in + k * stride + j * W), w));
    }
    for (size_t j = 0; j < N; ++j) narrow(out + j * W, sum[j]);
}

static void blend_bytes(const uint8_t * in, size_t stride, const int32_t * weights, size_t count, size_t n, uint8_t * out) {
    size_t i = 0;
    for (; i + 8 * W <= n; i += 8 * W) blend_some<8>(in + i, stride, weights, count, out + i);
    for (; i + W <= n; i += W) blend_some<1>(in + i, stride, weights, count, out + i);
    for (; i < n; ++i) {
        int32_t sum = 1 << (kWeightBits - 1);
        for (size_t k = 0; k < count; ++k) sum += in[k * stride + i] * weights[k];
        sum >>= kWeightBits;
        out[i] = static_cast<uint8_t>(sum < 0 ? 0 : sum > 255 ? 255 : sum);
    }
}

// The 4 bytes at the same place of W / 4 rows
static inline I widen_rows(const uint8_t * in, size_t stride) {
    uint8_t bytes[W];
    for (size_t r = 0; r < W / 4; ++r) std::memcpy(bytes + r * 4, in + r * stride, 4);
    return widen(bytes);
}

// 2 * W / 4 rows, or as many as there are
template <size_t Pixel, size_t N>
static inline void narrow_rows(const uint8_t * in, size_t stride, const size_t * first, const int32_t * weights, size_t count, size_t width, uint8_t * out, size_t out_stride) {
    for (size_t x = 0; x < width; ++x) {
        const uint8_t * from = in + first[x] * Pixel;
        const int32_t * w    = weights + x * count;
        I               sum[N];
        for (size_t j = 0; j < N; ++j) sum[j] = whole(1 << (kWeightBits - 1));
        for (size_t k = 0; k < count; ++k) {
            const I by = whole(w[k]);
            for (size_t j = 0; j < N; ++j) sum[j] = plus(sum[j], times(widen_rows(from + k * Pixel + j * (W / 4) * stride, stride), by));
        }
        for (size_t j = 0; j < N; ++j) {
            uint8_t bytes[W];
            narrow(bytes, sum[j]);
            for (size_t r = 0; r < W / 4; ++r) std::memcpy(out + (j * (W / 4) + r) * out_stride + x * Pixel, bytes + r * 4, Pixel);
        }
    }
}

template <size_t Pixel>
static inline void blend_pixels_of(const uint8_t * in, size_t stride, size_t rows, const size_t * first, const int32_t * weights, size_t count, size_t width, uint8_t * out, size_t out_stride) {
    constexpr size_t kRows = W / 4;
    size_t           y     = 0;
    // The last row is for the loop below, which reads nothing after it.
    for (; y + 4 * kRows < rows; y += 4 * kRows) narrow_rows<Pixel, 4>(in + y * stride, stride, first, weights, count, width, out + y * out_stride, out_stride);
    for (; y + kRows < rows; y += kRows) narrow_rows<Pixel, 1>(in + y * stride, stride, first, weights, count, width, out + y * out_stride, out_stride);
    for (; y < rows; ++y) {
        for (size_t x = 0; x < width; ++x) {
            for (size_t c = 0; c < Pixel; ++c) blend_bytes(in + y * stride + first[x] * Pixel + c, Pixel, weights + x * count, count, 1, out + y * out_stride + x * Pixel + c);
        }
    }
}

static void blend_pixels(const uint8_t * in, size_t stride, size_t rows, size_t channels, const size_t * first, const int32_t * weights, size_t count, size_t width, uint8_t * out,
                         size_t out_stride) {
    if (channels == 3) blend_pixels_of<3>(in, stride, rows, first, weights, count, width, out, out_stride);
    else blend_pixels_of<4>(in, stride, rows, first, weights, count, width, out, out_stride);
}

static void blend_floats(const float * in, size_t stride, const float * weights, size_t count, size_t n, float * out) {
    size_t i = 0;
    for (; i + kChunk <= n; i += kChunk) {
        float sum[kChunk];
        for (size_t j = 0; j < kChunk; ++j) sum[j] = in[i + j] * weights[0];
        for (size_t k = 1; k < count; ++k) {
            const float * x = in + k * stride + i;
            const float   w = weights[k];
            for (size_t j = 0; j < kChunk; ++j) sum[j] += x[j] * w;
        }
        for (size_t j = 0; j < kChunk; ++j) out[i + j] = sum[j];
    }
    for (; i < n; ++i) {
        float sum = in[i] * weights[0];
        for (size_t k = 1; k < count; ++k) sum += in[k * stride + i] * weights[k];
        out[i] = sum;
    }
}
