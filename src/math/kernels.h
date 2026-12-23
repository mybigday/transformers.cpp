#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// The inner loops of all numeric code. kernels.inc is compiled once for each instruction set, and the best
// one that the CPU has is chosen at run time.
namespace transformers::math {

struct FftStage {
    size_t        radix, groups, stride;
    const float * twiddles; // [groups][radix - 1] complex
    const float * roots;    // [radix] complex
};

struct FilterView { // only the part that is not zero
    size_t        first, count;
    const float * weights;
};

struct MelPlan {
    size_t             size; // of the FFT and the window
    const float *      window;
    const FftStage *   stages; // of a complex FFT of half the size, or of the full size when it is odd
    size_t             stage_count;
    const float *      split; // twiddles that make the real FFT from the half one; null when the size is odd
    const FilterView * filters;
    size_t             filter_count;
    bool               magnitude = false; // the filters are for the root of the power
};

constexpr size_t kBlock = 256; // of Kernels::mass

struct Kernels {
    const char * name;

    // Audio
    size_t       lanes; // frames that are processed at once

    // Power spectra of `lanes` frames of `plan.size` samples through the filters: filter f of frame i
    // goes to out[f * out_stride + i]. `scratch` has scratch_size() floats.
    void (*mel)(const MelPlan & plan, const float * const * frames, float * out, size_t out_stride, float * scratch);

    // x = log(max(x, floor)) * scale, for a floor that is a normal number. Returns the largest.
    float (*log)(float * x, size_t n, float floor, float scale);

    // x = max(x, floor) * scale + offset
    void (*scale)(float * x, size_t n, float floor, float scale, float offset);

    // out[i] = y[i] - coefficient * y[i - 1], where y = (x - mean) * scale and y[-1] = before. `out` can be `x`.
    void (*emphasize)(const float * x, size_t n, float mean, float scale, float coefficient, float before, float * out);

    void (*moments)(const float * x, size_t n, double * sum, double * squares);

    // out[i] = the median of x[i - 3] to x[i + 3]
    void (*median7)(const float * x, size_t n, float * out);

    float (*dot)(const float * a, const float * b, size_t n);

    // Logits
    size_t (*argmax)(const float * x, size_t n); // the first of the largest; ignores NaN

    float (*max)(const float * x, size_t n); // ignores NaN; -infinity when there is nothing else

    void (*divide)(float * x, size_t n, float by);

    // blocks[b] = the sum of exp(x - high) over block b of kBlock numbers, for x <= high.
    void (*mass)(const float * x, size_t n, float high, double * blocks);

    // The sum of exp(x - high) * (x - high).
    double (*moment)(const float * x, size_t n, float high);

    // The indices of all x >= threshold go to `out`, which has room for n. Returns how many.
    size_t (*at_least)(const float * x, size_t n, float threshold, uint32_t * out);

    void (*half_to_float)(const uint16_t * in, size_t n, float * out);

    // Images
    // out[i] = the sum of in[k * stride + i] * weights[k]. The weights for bytes are in units of 2^-22, and the sum is
    // rounded.
    void (*blend_bytes)(const uint8_t * in, size_t stride, const int32_t * weights, size_t count, size_t n, uint8_t * out);

    // The same along rows, for pixels of 3 or 4 bytes: pixel x of each row of `out` is the sum of the `count` pixels from
    // first[x] on, with weights[x * count + k]. Reads one byte after each row but the last ones, which it does one by one.
    void (*blend_pixels)(const uint8_t * in, size_t stride, size_t rows, size_t channels, const size_t * first, const int32_t * weights, size_t count, size_t width, uint8_t * out,
                         size_t out_stride);

    void (*blend_floats)(const float * in, size_t stride, const float * weights, size_t count, size_t n, float * out);
};

inline size_t scratch_size(const Kernels & k, size_t fft_size) { return k.lanes * (4 * fft_size + fft_size / 2 + 1); }

// Those that this CPU can run, the best one first.
const std::vector<const Kernels *> & available_kernels();

extern const Kernels kBaseline;
#if (defined(__x86_64__) || defined(_M_X64)) && !(defined(__MINGW32__) && !defined(__clang__)) // GCC does not align the stack for AVX on Windows
#define TFCPP_AVX2 1
extern const Kernels kAvx2;
#endif

} // namespace transformers::math
