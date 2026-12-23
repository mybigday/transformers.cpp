#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "math/random.h"
#include "math/standardize.h"
#include "transformers/error.h"
#include "transformers/registry.h"

#include <algorithm>
#include <memory>

namespace transformers {

namespace {

// Log-mel spectrogram whose filters each have the mean 0 and the variance 1 over the audio, as in NeMo:
// input_features [1, frames, mels], and an attention_mask that is 0 for the last frame.
class ParakeetFeatureExtractor final : public FeatureExtractor {
public:
    // `dither`: add a little noise, so that silence is never exactly that. Only some models were made with it.
    ParakeetFeatureExtractor(nlohmann::json config, bool dither) : FeatureExtractor(std::move(config)) {
        const auto & c = this->config();
        const int    fft = c.value("n_fft", 512), window = c.value("win_length", 400), hop = c.value("hop_length", 160), mels = c.value("feature_size", 80);
        if (fft < 2 || window < 2 || window > fft || hop <= 0 || mels <= 0) throw Error("invalid configuration of ParakeetFeatureExtractor");
        emphasis_ = c.value("preemphasis", 0.97f);
        if (dither) dither_ = c.value("dither", 1e-5f);

        const auto                 hann = math::hann_window(window, false);
        math::SpectrogramOptions options;
        options.window.resize(static_cast<size_t>(fft));
        std::copy(hann.begin(), hann.end(), options.window.begin() + (fft - window) / 2);
        options.hop      = static_cast<size_t>(hop);
        options.edge     = math::SpectrogramOptions::Edge::zero;
        options.before   = static_cast<size_t>(fft / 2);
        options.by_frame = true;
        options.filters  = c.contains("mel_filters") && c["mel_filters"].is_array() ? c["mel_filters"].get<math::Matrix>()
                                                                                    : math::mel_filter_bank(fft / 2 + 1, mels, 0, sampling_rate() / 2.0, sampling_rate());
        hop_             = options.hop;
        mels_            = options.filters.size();
        mel_             = std::make_unique<math::MelSpectrogram>(options);
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        const size_t n = samples.size(), used = n / hop_, frames = used + 1;
        if (used == 0) throw Error("the audio is too short");
        const auto &       k = mel_->kernels();
        std::vector<float> emphasized(n), noisy;
        if (dither_ > 0) {
            noisy.resize(n);
            math::Random(n, 0).normal(noisy.data(), n);
            for (size_t i = 0; i < n; ++i) noisy[i] = samples[i] + dither_ * noisy[i];
        }
        k.emphasize(noisy.empty() ? samples.data() : noisy.data(), n, 0, 1, emphasis_, 0, emphasized.data());

        const auto rows = static_cast<int64_t>(frames);
        Tensor     out  = Tensor::uninitialized(DType::f32, { 1, rows, static_cast<int64_t>(mels_) });
        float *    x    = out.as<float>();
        (*mel_)(emphasized.data(), n, n, frames, x);
        k.scale(x, used * mels_, 0, 1, 1.0f / (1 << 24));
        k.log(x, used * mels_, 1e-30f, 1);
        math::standardize_columns(x, used, mels_, 0, 1e-5);
        std::fill_n(x + used * mels_, mels_, 0.0f);

        std::vector<int64_t> mask(frames, 1);
        mask.back() = 0;
        return { { "input_features", make_value(std::move(out)) }, { "attention_mask", make_value(Tensor::from(DType::i64, { 1, rows }, mask)) } };
    }

private:
    size_t                                hop_, mels_;
    float                                 emphasis_, dither_ = 0;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

} // namespace

TFCPP_REGISTER(parakeet) {
    registry.add_feature_extractor("ParakeetFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<ParakeetFeatureExtractor>(c, false); });
    registry.add_feature_extractor("CohereAsrFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<ParakeetFeatureExtractor>(c, true); });
}

} // namespace transformers
