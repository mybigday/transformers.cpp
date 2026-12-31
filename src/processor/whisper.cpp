#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "transformers/error.h"
#include "transformers/registry.h"

#include <algorithm>
#include <memory>

namespace transformers {

namespace {

// Log-mel spectrogram of `n_samples` samples (30 seconds), or of all without truncation: input_features
// [1, mels, frames], and attention_mask [1, frames] with `return_attention_mask`.
class WhisperFeatureExtractor final : public FeatureExtractor {
public:
    explicit WhisperFeatureExtractor(nlohmann::json config) : FeatureExtractor(std::move(config)) {
        const auto & c = this->config();
        hop_           = c.value("hop_length", 160);
        samples_       = c.value("n_samples", 480000);
        const int fft = c.value("n_fft", 400), mels = c.value("feature_size", 80);
        if (hop_ <= 0 || samples_ <= 0 || fft < 2 || mels <= 0) throw Error("invalid configuration of WhisperFeatureExtractor");
        frames_ = std::min(samples_ / hop_, c.value("nb_max_frames", 3000));

        const auto filters = c.contains("mel_filters") && c["mel_filters"].is_array() ? c["mel_filters"].get<math::Matrix>()
                                                                                      : math::mel_filter_bank(fft / 2 + 1, mels, 0, 8000, sampling_rate());
        filters_           = static_cast<int64_t>(filters.size());
        mask_              = c.value("return_attention_mask", false);
        math::SpectrogramOptions options;
        options.window  = math::hann_window(fft);
        options.hop     = static_cast<size_t>(hop_);
        options.filters = filters;
        options.before  = static_cast<size_t>(fft / 2);
        mel_            = std::make_unique<math::MelSpectrogram>(options);
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions & options) const override {
        const bool   longer = !options.truncation && samples.size() > static_cast<size_t>(samples_);
        const bool   whole = longer || (!options.padding && samples.size() < static_cast<size_t>(samples_));
        const size_t total = whole ? samples.size() : static_cast<size_t>(samples_), frames = whole ? total / static_cast<size_t>(hop_) : static_cast<size_t>(frames_);
        Tensor       out    = Tensor::uninitialized(DType::f32, { 1, filters_, static_cast<int64_t>(frames) });
        const size_t n = out.count();
        const auto & k = mel_->kernels();
        (*mel_)(samples.data(), samples.size(), total, frames, out.as<float>());
        const float highest = k.log(out.as<float>(), n, 1e-10f, 0.434294481903251828f); // log10
        k.scale(out.as<float>(), n, highest - 8, 0.25f, 1);
        ValueMap values{ { "input_features", make_value(std::move(out)) } };
        if (mask_) { // 1 for each frame that begins in the audio, and 0 for those of the silence after it
            std::vector<int64_t> heard(frames);
            for (size_t t = 0; t < frames; ++t) heard[t] = t * static_cast<size_t>(hop_) < samples.size();
            values["attention_mask"] = make_value(Tensor::from(DType::i64, { 1, static_cast<int64_t>(frames) }, heard));
        }
        return values;
    }

private:
    int                                  hop_, samples_, frames_;
    int64_t                              filters_;
    bool                                 mask_;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

} // namespace

TFCPP_REGISTER(whisper) {
    registry.add_feature_extractor("WhisperFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<WhisperFeatureExtractor>(c); });
    // Its processor only passes audio on, as the base class does.
}

} // namespace transformers
