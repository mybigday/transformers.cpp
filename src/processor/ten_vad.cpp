#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "transformers/error.h"
#include "transformers/registry.h"

#include <cmath>

namespace transformers {

namespace {

// The logarithm of mel filters, and the pitch, all shifted and scaled: [1, windows, filters + 1]. As in transformers.js,
// the pitch is always that of silence; the model needs it little, and it takes longer than the rest.
class TenVadFeatureExtractor final : public FeatureExtractor {
public:
    explicit TenVadFeatureExtractor(nlohmann::json config) : FeatureExtractor(std::move(config)) {
        const auto & c    = this->config();
        const int    fft  = c.value("fft_size", 1024), window = c.value("window_size", 768), hop = c.value("hop_size", 256), mels = c.value("mel_bins", 40);
        const auto   mean = c.value("feature_means", std::vector<float>()), deviation = c.value("feature_stds", std::vector<float>());
        if (hop <= 0 || window <= 0 || fft < window || mels <= 0 || mean.size() != static_cast<size_t>(mels) + 1 || deviation.size() != mean.size()) throw Error("invalid configuration of TenVadFeatureExtractor");
        window_ = static_cast<size_t>(window);
        hop_    = static_cast<size_t>(hop);
        mels_   = static_cast<size_t>(mels);
        mean_   = mean;
        for (const float d : deviation) scale_.push_back(1 / d);

        math::SpectrogramOptions options;
        options.window       = math::hann_window(window, false);
        options.hop          = hop_;
        options.fft          = static_cast<size_t>(fft);
        options.pre_emphasis = 0.97f;
        options.by_frame     = true;
        options.filters      = math::htk_filter_bank(fft / 2 + 1, mels, 0, sampling_rate() / 2.0, sampling_rate());
        mel_                 = std::make_unique<math::MelSpectrogram>(options);
    }

protected:
    ValueMap extract(const std::vector<float> & audio, const FeatureOptions &) const override {
        if (audio.size() < window_) throw Error("the audio is shorter than one window");
        const size_t       frames = (audio.size() - window_) / hop_ + 1, size = mels_ + 1;
        std::vector<float> power(frames * mels_);
        (*mel_)(audio.data(), audio.size(), audio.size(), frames, power.data());
        Tensor out = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(frames), static_cast<int64_t>(size) });
        for (size_t t = 0; t < frames; ++t) {
            float * row = out.as<float>() + t * size;
            for (size_t m = 0; m < mels_; ++m) row[m] = (std::log(std::max(power[t * mels_ + m], 1e-20f)) - mean_[m]) * scale_[m];
            row[mels_] = -mean_[mels_] * scale_[mels_];
        }
        return { { "features", make_value(std::move(out)) } };
    }

private:
    size_t                                window_, hop_, mels_;
    std::vector<float>                    mean_, scale_;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

} // namespace

TFCPP_REGISTER(ten_vad_processor) {
    registry.add_feature_extractor("TenVadFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<TenVadFeatureExtractor>(c); });
}

} // namespace transformers
