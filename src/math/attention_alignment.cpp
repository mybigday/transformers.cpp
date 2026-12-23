#include "math/attention_alignment.h"

#include "transformers/error.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace transformers::math {

namespace {

// Each value becomes the median of `width` values around it. The ends are reflected.
void median_filter(const float * row, size_t n, size_t width, const Kernels & kernels, std::vector<float> & padded, float * out) {
    const size_t half = width / 2;
    padded.resize(n + 2 * half);
    std::copy_n(row, n, padded.begin() + static_cast<std::ptrdiff_t>(half));
    for (size_t i = 0; i < half; ++i) {
        padded[i]            = row[half - i];
        padded[half + n + i] = row[n - 2 - i];
    }
    if (width == 7) return kernels.median7(padded.data() + half, n, out);
    std::vector<float> window(width);
    for (size_t i = 0; i < n; ++i) {
        std::copy_n(padded.begin() + static_cast<std::ptrdiff_t>(i), width, window.begin());
        std::nth_element(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(half), window.end());
        out[i] = window[half];
    }
}

} // namespace

std::vector<size_t> align(float * weights, size_t heads, size_t tokens, size_t frames, size_t median_width, const Kernels & kernels) {
    if (tokens == 0) return {};
    if (heads == 0 || frames == 0 || median_width % 2 == 0) throw Error("invalid attention weights");

    std::vector<float> total(tokens * frames), mean(frames), deviation(frames), padded, smooth(frames);
    for (size_t h = 0; h < heads; ++h) {
        float * head = weights + h * tokens * frames;
        std::fill(mean.begin(), mean.end(), 0.0f);
        std::fill(deviation.begin(), deviation.end(), 0.0f);
        for (size_t t = 0; t < tokens; ++t) {
            for (size_t f = 0; f < frames; ++f) mean[f] += head[t * frames + f];
        }
        for (float & m : mean) m /= static_cast<float>(tokens);
        for (size_t t = 0; t < tokens; ++t) {
            for (size_t f = 0; f < frames; ++f) {
                const float d = head[t * frames + f] - mean[f];
                deviation[f] += d * d;
            }
        }
        // A frame that is the same for all tokens says nothing.
        for (float & d : deviation) d = d > 0 ? 1 / std::sqrt(d / static_cast<float>(tokens)) : 0;
        for (size_t t = 0; t < tokens; ++t) {
            float * row = head + t * frames;
            for (size_t f = 0; f < frames; ++f) row[f] = (row[f] - mean[f]) * deviation[f];
            const float * from = row;
            if (frames > median_width / 2) {
                median_filter(row, frames, median_width, kernels, padded, smooth.data());
                from = smooth.data();
            }
            for (size_t f = 0; f < frames; ++f) total[t * frames + f] += from[f];
        }
    }

    // The path from the first token and frame to the last ones with the most attention in total.
    enum Step : uint8_t { both, token, frame };
    const size_t         width = frames + 1;
    std::vector<uint8_t> steps((tokens + 1) * width, token);
    std::vector<float>   above(width, std::numeric_limits<float>::infinity()), cost(width);
    std::fill_n(steps.begin(), width, static_cast<uint8_t>(frame));
    above[0] = 0;
    for (size_t t = 1; t <= tokens; ++t) {
        cost[0] = std::numeric_limits<float>::infinity();
        for (size_t f = 1; f <= frames; ++f) {
            const float c0 = above[f - 1], c1 = above[f], c2 = cost[f - 1];
            const Step  step  = c0 < c1 && c0 < c2 ? both : c1 < c0 && c1 < c2 ? token : frame;
            steps[t * width + f] = step;
            cost[f] = (step == both ? c0 : step == token ? c1 : c2) - total[(t - 1) * frames + f - 1] / static_cast<float>(heads);
        }
        std::swap(above, cost);
    }
    std::vector<size_t> out(tokens);
    for (size_t t = tokens, f = frames; t > 0 || f > 0;) {
        if (t > 0) out[t - 1] = f > 0 ? f - 1 : 0; // the last one that is written is the first frame of the token
        const uint8_t step = steps[t * width + f];
        if (step != frame) --t;
        if (step != token) --f;
    }
    return out;
}

} // namespace transformers::math
