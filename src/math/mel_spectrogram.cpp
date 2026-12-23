#include "mel_spectrogram.h"

#include "transformers/error.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace transformers::math {

namespace {

constexpr double kPi = 3.14159265358979323846;

double hz_to_mel(double hz) { return hz >= 1000 ? 15 + std::log(hz / 1000) * 27 / std::log(6.4) : hz * 3 / 200; }
double mel_to_hz(double mel) { return mel >= 15 ? 1000 * std::exp(std::log(6.4) / 27 * (mel - 15)) : mel * 200 / 3; }

void push_root(std::vector<float> & out, size_t k, size_t n) { // exp(-2 pi i k / n)
    const double angle = -2 * kPi * static_cast<double>(k % n) / static_cast<double>(n);
    out.push_back(static_cast<float>(std::cos(angle)));
    out.push_back(static_cast<float>(std::sin(angle)));
}

} // namespace

namespace {

// Triangles between frequencies in Hz
Matrix triangles(const std::vector<double> & edges, int bins, int sampling_rate, bool unit_area) {
    Matrix out(edges.size() - 2, std::vector<double>(static_cast<size_t>(bins)));
    for (size_t f = 0; f < out.size(); ++f) {
        for (size_t b = 0; b < out[f].size(); ++b) {
            const double hz   = static_cast<double>(sampling_rate / 2) * static_cast<double>(b) / (bins - 1);
            const double up   = (hz - edges[f]) / (edges[f + 1] - edges[f]);
            const double down = (edges[f + 2] - hz) / (edges[f + 2] - edges[f + 1]);
            out[f][b]         = std::max(0.0, std::min(up, down)) * (unit_area ? 2 / (edges[f + 2] - edges[f]) : 1);
        }
    }
    return out;
}

std::vector<double> mel_edges(int bins, int filters, double low_hz, double high_hz, double (*to_mel)(double), double (*to_hz)(double)) {
    if (bins < 2 || filters < 1) throw Error("invalid mel filter bank");
    const double        low = to_mel(low_hz), high = to_mel(high_hz);
    std::vector<double> edges;
    for (int i = 0; i < filters + 2; ++i) edges.push_back(to_hz(low + (high - low) * i / (filters + 1)));
    return edges;
}

} // namespace

Matrix mel_filter_bank(int bins, int filters, double low_hz, double high_hz, int sampling_rate) {
    return triangles(mel_edges(bins, filters, low_hz, high_hz, hz_to_mel, mel_to_hz), bins, sampling_rate, true);
}

Matrix htk_filter_bank(int bins, int filters, double low_hz, double high_hz, int sampling_rate) {
    const auto to_mel = [](double hz) { return 2595 * std::log10(1 + hz / 700); };
    const auto to_hz  = [](double mel) { return 700 * (std::pow(10, mel / 2595) - 1); };
    return triangles(mel_edges(bins, filters, low_hz, high_hz, to_mel, to_hz), bins, sampling_rate, false);
}

Matrix kaldi_filter_bank(int bins, int filters, double low_hz, double high_hz, int sampling_rate) {
    if (bins < 2 || filters < 1) throw Error("invalid mel filter bank");
    const auto   mel = [](double hz) { return 1127 * std::log(1 + hz / 700); };
    const double low = mel(low_hz), step = (mel(high_hz) - low) / (filters + 1);
    Matrix       out(static_cast<size_t>(filters), std::vector<double>(static_cast<size_t>(bins)));
    for (size_t f = 0; f < out.size(); ++f) {
        const double left = low + step * static_cast<double>(f);
        for (size_t b = 0; b + 1 < out[f].size(); ++b) { // Kaldi leaves the last bin out
            const double at = mel(static_cast<double>(sampling_rate) / 2 * static_cast<double>(b) / (bins - 1));
            out[f][b]       = std::max(0.0, std::min(at - left, left + 2 * step - at) / step);
        }
    }
    return out;
}

namespace {

std::vector<double> cosine_window(int size, bool periodic, double offset, double power) {
    std::vector<double> out;
    for (int i = 0; i < size; ++i) out.push_back(std::pow(offset - (1 - offset) * std::cos(2 * kPi * i / (periodic ? size : size - 1)), power));
    return out;
}

} // namespace

std::vector<double> hann_window(int size, bool periodic) { return cosine_window(size, periodic, 0.5, 1); }
std::vector<double> hamming_window(int size, bool periodic) { return cosine_window(size, periodic, 0.54, 1); }
std::vector<double> povey_window(int size) { return cosine_window(size, false, 0.5, 0.85); }

MelSpectrogram::MelSpectrogram(const SpectrogramOptions & options, const Kernels & kernels) : kernels_(kernels), options_(options), length_(options.window.size()) {
    const size_t   n       = options.fft ? options.fft : length_;
    const Matrix & filters = options.filters;
    for (const double w : options.window) window_.push_back(static_cast<float>(w));
    if (length_ < 2 || length_ > n || options.hop == 0) throw Error("invalid spectrogram: the window needs 2 samples or more and must fit the FFT, and the hop 1");
    window_.resize(n);
    options_.window.clear();
    options_.filters.clear();

    const size_t length = n % 2 ? n : n / 2; // of the complex FFT
    if (n % 2 == 0) {
        for (size_t k = 0; k <= length / 2; ++k) push_root(split_, k, n);
    }
    for (size_t rest = length, stride = 1; rest > 1;) {
        size_t radix = rest % 4 == 0 ? 4 : 2;
        while (rest % radix) ++radix;
        const size_t       groups = rest / radix;
        std::vector<float> twiddles, roots;
        for (size_t g = 0; g < groups; ++g) {
            for (size_t r = 1; r < radix; ++r) push_root(twiddles, g * r, rest);
        }
        for (size_t r = 0; r < radix; ++r) push_root(roots, r, radix);
        stages_.push_back({ radix, groups, stride, twiddles.data(), roots.data() });
        tables_.push_back(std::move(twiddles)); // moving keeps data()
        tables_.push_back(std::move(roots));
        stride *= radix;
        rest = groups;
    }

    std::vector<size_t> offsets;
    for (const auto & f : filters) {
        if (f.size() != n / 2 + 1) throw Error("the mel filters do not fit the FFT size");
        size_t first = 0, last = f.size();
        while (first < last && f[first] == 0) ++first;
        while (last > first && f[last - 1] == 0) --last;
        offsets.push_back(weights_.size());
        for (size_t i = first; i < last; ++i) weights_.push_back(static_cast<float>(f[i]));
        filters_.push_back({ first, last - first, nullptr });
    }
    for (size_t i = 0; i < filters_.size(); ++i) filters_[i].weights = weights_.data() + offsets[i];

    plan_ = { n, window_.data(), stages_.data(), stages_.size(), n % 2 ? nullptr : split_.data(), filters_.data(), filters_.size(), options.magnitude };
}

void MelSpectrogram::operator()(const float * samples, size_t count, size_t total, size_t frames, float * out) const {
    using Edge = SpectrogramOptions::Edge;
    const size_t n = plan_.size, hop = options_.hop, before = options_.before, lanes = kernels_.lanes, filters = filters_.size();
    const bool   changed = options_.remove_mean || options_.pre_emphasis != 0 || options_.scale != 1;
    if (total <= (options_.edge == Edge::reflect ? before : 0)) throw Error("the audio is too short");
    count = std::min(count, total);

    // Sample `at` of the audio with what is around it.
    const auto last   = static_cast<int64_t>(total) - 1;
    const auto sample = [&](int64_t at) {
        while (options_.edge != Edge::zero && (at < 0 || at > last)) {
            const int64_t mirror = options_.edge == Edge::mirror;
            at                   = at < 0 ? -at - mirror : 2 * last - at + mirror;
        }
        return at >= 0 && at < static_cast<int64_t>(count) ? samples[at] : 0.0f;
    };

    std::vector<float>         scratch(scratch_size(kernels_, n)), edges(lanes * n), part(lanes * filters);
    std::vector<const float *> pointers(lanes);
    for (size_t t = 0; t < frames; t += lanes) {
        const size_t used = std::min(lanes, frames - t);
        // Only zeros, as most of the 30 seconds that Whisper needs often are.
        const bool silent = t * hop >= before + count && (options_.edge == Edge::zero || (t + used - 1) * hop + length_ <= before + total);
        for (size_t l = 0; l < lanes && !silent; ++l) {
            const size_t start = (t + l) * hop; // in the audio with what is before it
            const bool   inside = l < used && start >= before && start - before + n <= count;
            float *      frame  = edges.data() + l * n;
            pointers[l]         = inside && !changed ? samples + (start - before) : frame;
            if (pointers[l] != frame) continue;
            const float * from = inside ? samples + (start - before) : frame;
            for (size_t i = 0; i < length_ && !inside; ++i) frame[i] = l < used ? sample(static_cast<int64_t>(start + i) - static_cast<int64_t>(before)) : 0;
            if (changed) {
                double sum = 0, squares = 0;
                if (options_.remove_mean) kernels_.moments(from, length_, &sum, &squares);
                const float mean = static_cast<float>(sum / static_cast<double>(length_));
                kernels_.emphasize(from, length_, mean, options_.scale, options_.pre_emphasis, (from[0] - mean) * options_.scale, frame);
            }
        }
        const bool direct = used == lanes && !options_.by_frame && !silent;
        if (silent) {
            std::fill(part.begin(), part.end(), 0.0f);
        } else {
            kernels_.mel(plan_, pointers.data(), direct ? out + t : part.data(), direct ? frames : lanes, scratch.data());
        }
        if (direct) continue;
        for (size_t f = 0; f < filters; ++f) {
            const float * row = part.data() + f * lanes;
            if (options_.by_frame) {
                for (size_t l = 0; l < used; ++l) out[(t + l) * filters + f] = row[l];
            } else {
                std::copy_n(row, used, out + f * frames + t);
            }
        }
    }
}

} // namespace transformers::math
