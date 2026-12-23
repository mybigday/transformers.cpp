#pragma once

#include "kernels.h"

#include <vector>

namespace transformers::math {

using Matrix = std::vector<std::vector<double>>;

// Triangular filters on the Slaney mel scale, each with unit area: [filters][bins].
Matrix mel_filter_bank(int bins, int filters, double low_hz, double high_hz, int sampling_rate);

// On the mel scale of HTK, with a height of 1
Matrix htk_filter_bank(int bins, int filters, double low_hz, double high_hz, int sampling_rate);

// Those of Kaldi: on another mel scale, triangles in mel and not in Hz, and with a height of 1.
Matrix kaldi_filter_bank(int bins, int filters, double low_hz, double high_hz, int sampling_rate);

// Periodic ones are for a window that repeats after `size` samples, the others end as they begin.
std::vector<double> hann_window(int size, bool periodic = true);
std::vector<double> hamming_window(int size, bool periodic = true);
std::vector<double> povey_window(int size); // of Kaldi; not periodic

struct SpectrogramOptions {
    std::vector<double> window;
    size_t              hop = 0;
    size_t              fft = 0; // 0: as long as the window; else frames have zeros after them
    Matrix              filters;

    // What is before the first sample and after the last one: b a | a b (mirror), c b | a b c (reflect), or 0
    enum class Edge { reflect, mirror, zero };
    Edge   edge   = Edge::reflect;
    size_t before = 0; // how many samples before the audio the first frame begins

    // As Kaldi treats each frame, before the window
    bool  remove_mean  = false;
    float pre_emphasis = 0;
    float scale        = 1;

    bool magnitude = false; // the filters are for magnitudes, not for power
    bool by_frame  = false; // [frames][filters] instead of [filters][frames]
};

// Spectrogram of power through a filter bank. The FFT is fast for sizes with prime factors up to 5. Make one and
// use it many times, from any thread.
class MelSpectrogram {
public:
    explicit MelSpectrogram(const SpectrogramOptions & options, const Kernels & kernels = *available_kernels()[0]);
    MelSpectrogram(const MelSpectrogram &)             = delete;
    MelSpectrogram & operator=(const MelSpectrogram &) = delete;

    // Of `count` samples followed by zeros up to `total`.
    void operator()(const float * samples, size_t count, size_t total, size_t frames, float * out) const;

    const Kernels & kernels() const { return kernels_; }

private:
    const Kernels &         kernels_;
    SpectrogramOptions      options_; // without the window and the filters
    size_t                  length_;  // of the window
    std::vector<float>      window_, split_, weights_;
    std::vector<FilterView> filters_;
    std::vector<FftStage>   stages_;
    std::vector<std::vector<float>> tables_;
    MelPlan                 plan_;
};

} // namespace transformers::math
