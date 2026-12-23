#include "math/resample_audio.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace transformers::math {

namespace {

constexpr double kPi = 3.14159265358979323846, kZeros = 64, kRolloff = 0.9475937167399596, kBeta = 14.769656459379492;

double bessel_i0(double x) {
    double sum = 1, term = 1;
    for (int k = 1; term > sum * 1e-17; ++k) {
        term *= x / (2 * k) * (x / (2 * k));
        sum += term;
    }
    return sum;
}

} // namespace

std::vector<float> resample_audio(const float * in, size_t size, int from, int to, const Kernels & kernels) {
    if (from <= 0 || to <= 0) throw std::invalid_argument("audio must have a sampling rate");
    if (from == to) return { in, in + size };
    const size_t divisor = static_cast<size_t>(std::gcd(from, to)), up = static_cast<size_t>(to) / divisor, down = static_cast<size_t>(from) / divisor;

    // Output i is around i * down / up of the input, which is between two samples in `up` different ways. Each has its own weights.
    const double       cutoff = std::min(1.0, static_cast<double>(up) / static_cast<double>(down)) * kRolloff;
    const auto         reach  = static_cast<size_t>(std::ceil(kZeros / cutoff));
    const size_t       taps   = 2 * reach + 1;
    const size_t       count  = (size * up + down - 1) / down;
    std::vector<float> weights(std::min(up, count) * taps);
    const double       top = bessel_i0(kBeta);
    for (size_t phase = 0; phase * taps < weights.size(); ++phase) {
        const double between = static_cast<double>(phase * down % up) / static_cast<double>(up);
        for (size_t k = 0; k < taps; ++k) {
            const double t = (static_cast<double>(k) - static_cast<double>(reach) - between) * cutoff, x = t / kZeros;
            if (std::abs(x) >= 1) continue;
            const double sinc             = t == 0 ? 1 : std::sin(kPi * t) / (kPi * t);
            weights[phase * taps + k] = static_cast<float>(sinc * bessel_i0(kBeta * std::sqrt(1 - x * x)) / top * cutoff);
        }
    }

    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t middle = i * down / up; // the first weight is for middle - reach
        const size_t skip   = middle < reach ? reach - middle : 0, first = middle + skip - reach;
        const size_t end    = std::min(taps, size + reach - middle);
        out[i]              = kernels.dot(in + first, weights.data() + i % up * taps + skip, end - skip);
    }
    return out;
}

} // namespace transformers::math
