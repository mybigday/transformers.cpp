// Signal processing against slow and simple versions of the same, with every instruction set that
// this CPU has.
#include "check.h"
#include "math/attention_alignment.h"
#include "math/mel_spectrogram.h"
#include "math/resample_audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

using namespace transformers;

namespace {

constexpr double kPi = 3.14159265358979323846;

std::vector<float> noise(size_t n) {
    std::vector<float> out;
    uint64_t           x = 1;
    for (size_t i = 0; i < n; ++i) {
        x = x * 16807 % 2147483647;
        out.push_back(static_cast<float>(static_cast<double>(x) / 2147483647 - 0.5));
    }
    return out;
}

double power(const std::vector<float> & samples, size_t total, const std::vector<double> & window, size_t hop, size_t t, size_t bin) {
    const auto   n = static_cast<int64_t>(window.size()), length = static_cast<int64_t>(total);
    double       re = 0, im = 0;
    for (int64_t i = 0; i < n; ++i) {
        int64_t at = static_cast<int64_t>(t * hop) + i - n / 2;
        if (at < 0) at = -at;
        if (at >= length) at = 2 * (length - 1) - at;
        if (at < 0 || at >= static_cast<int64_t>(samples.size())) continue;
        const double x     = samples[static_cast<size_t>(at)] * window[static_cast<size_t>(i)];
        const double angle = -2 * kPi * static_cast<double>(static_cast<int64_t>(bin) * i % n) / static_cast<double>(n);
        re += x * std::cos(angle);
        im += x * std::sin(angle);
    }
    return re * re + im * im;
}

math::SpectrogramOptions options(std::vector<double> window, size_t hop, math::Matrix filters) {
    math::SpectrogramOptions o;
    o.before  = window.size() / 2;
    o.window  = std::move(window);
    o.hop     = hop;
    o.filters = std::move(filters);
    return o;
}

void test_spectrogram(const math::Kernels & kernels) {
    double worst = 0;
    for (const size_t n : { 2, 3, 4, 5, 6, 8, 9, 14, 25, 30, 97, 194, 240, 400, 480, 512 }) {
        const size_t hop = n / 3 + 1, frames = 23, bins = n / 2 + 1, total = hop * 22;
        const auto   window = math::hann_window(static_cast<int>(n));
        math::Matrix  each(bins, std::vector<double>(bins)); // one filter for each bin
        for (size_t b = 0; b < bins; ++b) each[b][b] = 1;
        const math::MelSpectrogram spectrogram(options(window, hop, each), kernels);
        for (const size_t count : { total, total / 3, size_t(1) }) { // the rest is zeros
            const auto         samples = noise(count);
            std::vector<float> out(bins * frames, -1);
            spectrogram(samples.data(), count, total, frames, out.data());
            for (size_t b = 0; b < bins; ++b) {
                for (size_t t = 0; t < frames; ++t) worst = std::max(worst, std::abs(out[b * frames + t] - power(samples, total, window, hop, t, b)) / static_cast<double>(n));
            }
        }
    }
    std::printf("%s: spectrogram, largest error %.2g\n", kernels.name, worst);
    CHECK(worst < 1e-6);
}

void test_log(const math::Kernels & kernels) {
    double worst = 0;
    for (const size_t n : { 1, 63, 64, 65, 20000 }) {
        std::vector<float> x;
        for (size_t i = 0; i < n; ++i) x.push_back(static_cast<float>(std::exp(-25 + 45 * static_cast<double>(i) / static_cast<double>(n))));
        auto        y       = x;
        const float largest = kernels.log(y.data(), n, 1e-10f, 1);
        CHECK(largest == *std::max_element(y.begin(), y.end()));
        for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(y[i] - std::log(std::max(static_cast<double>(x[i]), static_cast<double>(1e-10f)))));
        kernels.scale(y.data(), n, 0, 2, 1);
        for (size_t i = 0; i < n; ++i) CHECK(y[i] >= 1);
    }
    std::printf("%s: log, largest error %.2g\n", kernels.name, worst);
    CHECK(worst < 3e-6);
}

void test_audio(const math::Kernels & kernels) {
    for (const size_t n : { 1, 7, 64, 65, 1025, 5000 }) {
        const auto x = noise(n);
        double     sum = 0, squares = 0, s = 0, q = 0;
        for (const float v : x) sum += v, squares += static_cast<double>(v) * v;
        kernels.moments(x.data(), n, &s, &q);
        CHECK(std::abs(s - sum) < 1e-3 && std::abs(q - squares) < 1e-3);

        auto y = x;
        kernels.emphasize(y.data(), n, 0.25f, 2, 0.97f, 3, y.data()); // in place
        for (size_t i = 0; i < n; ++i) CHECK(std::abs(y[i] - ((x[i] - 0.25f) * 2 - 0.97f * (i ? (x[i - 1] - 0.25f) * 2 : 3))) < 1e-6);

        std::vector<float> padded(n + 6), out(n);
        for (size_t i = 0; i < n + 6; ++i) padded[i] = x[(i * 31) % n];
        kernels.median7(padded.data() + 3, n, out.data());
        for (size_t i = 0; i < n; ++i) {
            std::vector<float> window(padded.begin() + static_cast<std::ptrdiff_t>(i), padded.begin() + static_cast<std::ptrdiff_t>(i + 7));
            std::sort(window.begin(), window.end());
            CHECK(out[i] == window[3]);
        }
        CHECK(kernels.argmax(x.data(), n) == static_cast<size_t>(std::max_element(x.begin(), x.end()) - x.begin()));
        CHECK(std::abs(kernels.dot(x.data(), x.data() + n / 2, n - n / 2) - std::inner_product(x.data() + n / 2, x.data() + n, x.data(), 0.0f)) < 1e-5f * static_cast<float>(n));
        const std::vector<float> same(n, 1.5f);
        CHECK(kernels.argmax(same.data(), n) == 0);
    }
    const std::vector<float> nothing(40, -std::numeric_limits<float>::infinity());
    CHECK(kernels.argmax(nothing.data(), nothing.size()) == 0);

    // Three tokens that look at frames 10-29, 30-34 and 35-99, one head less clearly than the other.
    std::vector<float> weights;
    for (const float clear : { 1.0f, 0.3f }) {
        const auto rest = noise(300);
        for (size_t t = 0; t < 3; ++t) {
            const size_t from[] = { 10, 30, 35, 100 };
            for (size_t f = 0; f < 100; ++f) weights.push_back(clear * (f >= from[t] && f < from[t + 1]) + 0.05f * rest[t * 100 + f]);
        }
    }
    const auto starts = math::align(weights.data(), 2, 3, 100, 7, kernels);
    CHECK(starts[0] == 0 && starts[1] == 30 && starts[2] == 35);
}

void test_resample(const math::Kernels & kernels) {
    const auto wave = [](double frequency, int rate, size_t size) {
        std::vector<float> out(size);
        for (size_t i = 0; i < size; ++i) out[i] = static_cast<float>(std::sin(2 * kPi * frequency * static_cast<double>(i) / rate));
        return out;
    };
    for (const auto & [from, to] : std::vector<std::pair<int, int>>{ { 44100, 16000 }, { 48000, 16000 }, { 8000, 16000 }, { 22050, 24000 } }) {
        const auto in = wave(1000, from, static_cast<size_t>(from)), out = math::resample_audio(in.data(), in.size(), from, to, kernels), right = wave(1000, to, static_cast<size_t>(to));
        CHECK(out.size() == right.size());
        for (size_t i = 1000; i + 1000 < out.size(); ++i) CHECK(std::abs(out[i] - right[i]) < 1e-4f);
    }
    const auto high = wave(10000, 48000, 48000), gone = math::resample_audio(high.data(), high.size(), 48000, 16000, kernels); // more than 16000 / 2
    for (size_t i = 1000; i + 1000 < gone.size(); ++i) CHECK(std::abs(gone[i]) < 1e-4f);
    CHECK(math::resample_audio(high.data(), 1, 48000, 16000, kernels).size() == 1 && math::resample_audio(high.data(), 0, 48000, 16000, kernels).empty());
    CHECK(math::resample_audio(high.data(), 100, 16000, 16000, kernels) == std::vector<float>(high.begin(), high.begin() + 100));
}

} // namespace

int main() {
    for (const auto * kernels : math::available_kernels()) {
        test_spectrogram(*kernels);
        test_log(*kernels);
        test_audio(*kernels);
        test_resample(*kernels);
    }
    CHECK_ERROR(math::MelSpectrogram(options({ 1 }, 1, {})), "invalid spectrogram");
    CHECK_ERROR(math::MelSpectrogram(options({ 1, 1 }, 1, { { 1 } })), "do not fit");
    float one = 1;
    CHECK_ERROR(math::MelSpectrogram(options({ 1, 1, 1, 1 }, 1, {}))(&one, 1, 2, 1, &one), "too short");
    std::puts("ok");
}
