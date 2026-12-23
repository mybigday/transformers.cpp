#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "math/standardize.h"
#include "transformers/error.h"
#include "transformers/registry.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace transformers {

namespace {

using json = nlohmann::json;

ValueMap features(Tensor values, std::vector<int64_t> mask) {
    const auto frames = static_cast<int64_t>(mask.size());
    return { { "input_features", make_value(std::move(values)) }, { "attention_mask", make_value(Tensor::from(DType::i64, { 1, frames }, mask)) } };
}

// The log-mel filter banks of Kaldi (`compute-fbank-feats`, `kaldi-native-fbank`), without dither.
class KaldiFeatureExtractor : public FeatureExtractor {
public:
    // `defaults` are for what the config does not say.
    KaldiFeatureExtractor(json config, const json & defaults) : FeatureExtractor(std::move(config)) {
        json c = defaults;
        c.update(this->config());
        const int    rate = sampling_rate();
        const double high = c.value("high_freq", 0.0), nyquist = rate / 2.0;
        const int    window = static_cast<int>(std::lround(rate * c.value("frame_length", 25.0) / 1000)), hop = static_cast<int>(std::lround(rate * c.value("frame_shift", 10.0) / 1000));
        const auto   type  = c.value("window_type", "povey");
        if (window < 2 || hop <= 0 || c.value("num_mel_bins", 80) <= 0) throw Error("invalid configuration of a Kaldi feature extractor");
        size_t fft = 1;
        while (fft < static_cast<size_t>(window)) fft *= 2;

        math::SpectrogramOptions options;
        if (type == "povey") {
            options.window = math::povey_window(window);
        } else if (type == "hamming") {
            options.window = math::hamming_window(window, false);
        } else if (type == "hanning" || type == "hann") {
            options.window = math::hann_window(window, false);
        } else {
            throw Error("the window type '" + type + "' is not supported");
        }
        snip_edges_          = c.value("snip_edges", true);
        window_              = static_cast<size_t>(window);
        hop_                 = static_cast<size_t>(hop);
        options.hop          = hop_;
        options.fft          = fft;
        options.edge         = math::SpectrogramOptions::Edge::mirror;
        options.before       = snip_edges_ ? 0 : window_ / 2 - std::min(window_ / 2, hop_ / 2);
        options.remove_mean  = true;
        options.pre_emphasis = 0.97f;
        options.scale        = c.value("waveform_scale", 1.0f);
        options.by_frame     = true;
        options.filters      = math::kaldi_filter_bank(static_cast<int>(fft / 2 + 1), c.value("num_mel_bins", 80), c.value("low_freq", 20.0), high > 0 ? high : nyquist + high, rate);
        mels_                = options.filters.size();
        mel_                 = std::make_unique<math::MelSpectrogram>(options);
    }

protected:
    size_t mels() const { return mels_; }

    // [1, frames, mels]
    Tensor filter_banks(const std::vector<float> & samples) const {
        const size_t n = samples.size(), frames = snip_edges_ ? (n < window_ ? 0 : 1 + (n - window_) / hop_) : (n + hop_ / 2) / hop_;
        if (frames == 0) throw Error("the audio is too short");
        Tensor out = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(frames), static_cast<int64_t>(mels_) });
        (*mel_)(samples.data(), n, n, frames, out.as<float>());
        mel_->kernels().log(out.as<float>(), out.count(), 1.1920928955078125e-7f, 1);
        return out;
    }

    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        Tensor     out    = filter_banks(samples);
        const auto frames = static_cast<size_t>(out.shape()[1]);
        return features(std::move(out), std::vector<int64_t>(frames, 1));
    }

private:
    bool                                  snip_edges_;
    size_t                                window_, hop_, mels_;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

// As the WavFrontend of FunASR: each frame has `lfr_m` of the filter bank, `lfr_n` after those of the frame
// before, and is shifted and scaled by constants of the model.
class SenseVoiceFeatureExtractor final : public KaldiFeatureExtractor {
public:
    explicit SenseVoiceFeatureExtractor(json config)
        : KaldiFeatureExtractor(std::move(config), { { "window_type", "hamming" }, { "waveform_scale", 32768.0f } }) {
        const auto & c = this->config();
        stack_         = c.value("lfr_m", size_t(7));
        hop_           = c.value("lfr_n", size_t(6));
        shift_         = c.value("cmvn_shift", std::vector<float>());
        scale_         = c.value("cmvn_scale", std::vector<float>());
        if (stack_ == 0 || hop_ == 0 || shift_.size() != stack_ * mels() || scale_.size() != shift_.size()) throw Error("invalid configuration of SenseVoiceFeatureExtractor");
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        const Tensor banks  = filter_banks(samples);
        const auto   last   = banks.shape()[1] - 1;
        const size_t frames = (static_cast<size_t>(last) + hop_) / hop_, size = stack_ * mels();
        Tensor       out    = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(frames), static_cast<int64_t>(size) });
        for (size_t t = 0; t < frames; ++t) {
            float * row = out.as<float>() + t * size;
            for (size_t i = 0; i < stack_; ++i) { // the first and the last frame are repeated at the ends
                const int64_t at = static_cast<int64_t>(t * hop_ + i) - static_cast<int64_t>((stack_ - 1) / 2);
                std::copy_n(banks.as<float>() + static_cast<size_t>(std::clamp<int64_t>(at, 0, last)) * mels(), mels(), row + i * mels());
            }
            for (size_t i = 0; i < size; ++i) row[i] = (row[i] + shift_[i]) * scale_[i];
        }
        return features(std::move(out), std::vector<int64_t>(frames, 1));
    }

private:
    size_t             stack_, hop_;
    std::vector<float> shift_, scale_;
};

// Of SeamlessM4T and wav2vec2-bert: filters have the mean 0 and the variance 1, and `stride` frames become one.
class SeamlessFeatureExtractor final : public KaldiFeatureExtractor {
public:
    explicit SeamlessFeatureExtractor(json config) : KaldiFeatureExtractor(std::move(config), { { "waveform_scale", 32768.0f } }), stride_(this->config().value("stride", size_t(2))) {
        if (stride_ == 0) throw Error("invalid configuration of SeamlessM4TFeatureExtractor");
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        Tensor       banks = filter_banks(samples);
        const auto   used  = static_cast<size_t>(banks.shape()[1]);
        const size_t rows  = (used + stride_ - 1) / stride_;
        math::standardize_columns(banks.as<float>(), used, mels(), 1e-7, 0);
        Tensor out = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(rows), static_cast<int64_t>(stride_ * mels()) });
        std::copy_n(banks.as<float>(), banks.count(), out.as<float>());
        std::fill(out.as<float>() + banks.count(), out.as<float>() + out.count(), config().value("padding_value", 0.0f));
        std::vector<int64_t> mask(rows, 1);
        if (used % stride_) mask.back() = 0; // the last one is not complete
        return features(std::move(out), std::move(mask));
    }

private:
    size_t stride_;
};

// Of the Audio Spectrogram Transformer: always `max_length` frames, shifted and scaled by the mean and the deviation of
// AudioSet, as input_values.
class ASTFeatureExtractor final : public KaldiFeatureExtractor {
public:
    explicit ASTFeatureExtractor(json config)
        : KaldiFeatureExtractor(std::move(config), { { "window_type", "hanning" }, { "num_mel_bins", 128 } }), frames_(this->config().value("max_length", size_t(1024))) {
        if (!this->config().value("do_normalize", true)) return;
        mean_ = this->config().value("mean", -4.2677393f);
        std_  = this->config().value("std", 4.5689974f) * 2;
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        const Tensor banks = filter_banks(samples);
        Tensor       out(DType::f32, { 1, static_cast<int64_t>(frames_), static_cast<int64_t>(mels()) }); // zeros at the end
        std::copy_n(banks.as<float>(), std::min(banks.count(), out.count()), out.as<float>());
        std::transform(out.as<float>(), out.as<float>() + out.count(), out.as<float>(), [&](float x) { return (x - mean_) / std_; });
        return { { "input_values", make_value(std::move(out)) } };
    }

private:
    size_t frames_;
    float  mean_ = 0, std_ = 1;
};

} // namespace

TFCPP_REGISTER(kaldi) {
    registry.add_feature_extractor("ASTFeatureExtractor", [](const json & c) { return std::make_shared<ASTFeatureExtractor>(c); });
    registry.add_feature_extractor("ZipformerFeatureExtractor", [](const json & c) { return std::make_shared<KaldiFeatureExtractor>(c, json::object()); });
    registry.add_feature_extractor("SenseVoiceFeatureExtractor", [](const json & c) { return std::make_shared<SenseVoiceFeatureExtractor>(c); });
    registry.add_feature_extractor("SeamlessM4TFeatureExtractor", [](const json & c) { return std::make_shared<SeamlessFeatureExtractor>(c); });
}

} // namespace transformers
