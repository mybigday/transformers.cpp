#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "math/resample.h"
#include "transformers/error.h"
#include "transformers/model.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <memory>

namespace transformers {

namespace {

// Log-mel spectrogram in dB of `max_length_s` seconds: input_features [1, channels, frames, mels]. Shorter audio is
// repeated. Of longer audio, transformers takes a random part, and this the one in the middle.
class ClapFeatureExtractor final : public FeatureExtractor {
public:
    explicit ClapFeatureExtractor(nlohmann::json config) : FeatureExtractor(std::move(config)) {
        const auto & c    = this->config();
        const int    fft  = c.value("fft_window_size", 1024), mels = c.value("feature_size", 64), hop = c.value("hop_length", 480);
        const double low  = c.value("frequency_min", 0.0), high = c.value("frequency_max", 14000.0);
        const auto   cut  = string_or(c, "truncation", "fusion");
        padding_          = string_or(c, "padding", "repeatpad");
        fusion_           = cut == "fusion";
        samples_          = c.value("max_length_s", size_t(10)) * static_cast<size_t>(sampling_rate());
        if (hop <= 0 || samples_ == 0 || fft < 2 || mels <= 0 || (!fusion_ && cut != "rand_trunc")) throw Error("invalid configuration of ClapFeatureExtractor");
        hop_  = static_cast<size_t>(hop);
        mels_ = static_cast<size_t>(mels);
        math::SpectrogramOptions options;
        options.window   = math::hann_window(fft);
        options.hop      = hop_;
        options.before   = static_cast<size_t>(fft / 2);
        options.by_frame = true;
        options.filters  = (fusion_ ? math::htk_filter_bank : math::mel_filter_bank)(fft / 2 + 1, mels, low, high, sampling_rate());
        mel_             = std::make_unique<math::MelSpectrogram>(options);
    }

protected:
    ValueMap extract(const std::vector<float> & audio, const FeatureOptions &) const override {
        if (audio.empty()) throw Error("the audio is empty");
        std::vector<float> samples = audio;
        if (audio.size() < samples_) {
            // As often as all of it fits, and with "repeat" also a part
            const size_t whole = padding_ == "repeat" ? samples_ : padding_ == "repeatpad" ? samples_ / audio.size() * audio.size() : audio.size();
            samples.resize(samples_);
            for (size_t i = audio.size(); i < whole; ++i) samples[i] = samples[i - audio.size()];
        } else if (audio.size() > samples_ && !fusion_) {
            const auto begin = audio.begin() + static_cast<std::ptrdiff_t>((audio.size() - samples_) / 2);
            samples.assign(begin, begin + static_cast<std::ptrdiff_t>(samples_));
        }
        const size_t frames = samples_ / hop_ + 1, total = samples.size() / hop_ + 1, plane = frames * mels_;
        const Shape  shape{ 1, fusion_ ? 4 : 1, static_cast<int64_t>(frames), static_cast<int64_t>(mels_) };
        Tensor       out = Tensor::uninitialized(DType::f32, shape);
        std::vector<float> all;
        float *            x = out.as<float>();
        if (total != frames) {
            all.resize(total * mels_);
            x = all.data();
        }
        (*mel_)(samples.data(), samples.size(), samples.size(), total, x);
        mel_->kernels().log(x, total * mels_, 1e-10f, 4.34294481903251828f); // dB
        if (!fusion_) return { { "input_features", make_value(std::move(out)) } };

        // All of it at a lower rate, and a part that begins in each third. transformers takes random ones, this the middle.
        float * to = out.as<float>();
        if (total == frames) {
            for (size_t i = 1; i < 4; ++i) std::copy_n(to, plane, to + i * plane);
        } else {
            math::interpolate(x, mels_, total, to, mels_, frames);
            const size_t starts = total - frames + 1, third = starts / 3, more = starts % 3;
            for (size_t i = 0; i < 3; ++i) {
                const size_t size = third + (i < more ? 1 : 0), at = size ? i * third + std::min(i, more) + size / 2 : 0;
                std::copy_n(x + at * mels_, plane, to + (i + 1) * plane);
            }
        }
        return { { "input_features", make_value(std::move(out)) }, { "is_longer", make_value(to_integers(DType::boolean, { 1, 1 }, { 1 })) } };
    }

private:
    size_t                                hop_, mels_, samples_;
    bool                                  fusion_;
    std::string                           padding_;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

} // namespace

TFCPP_REGISTER(clap_processor) {
    registry.add_feature_extractor("ClapFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<ClapFeatureExtractor>(c); });
}

} // namespace transformers
