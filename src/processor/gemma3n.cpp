#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "processor/multimodal_processor.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace transformers {

namespace {

// Logarithms of a mel spectrogram of magnitudes: input_features [1, frames, mels], and input_features_mask for frames that
// have audio. That of Gemma 4 begins with half a frame of zeros, and sees the floor in another way.
class GemmaAudioFeatureExtractor final : public FeatureExtractor {
public:
    GemmaAudioFeatureExtractor(nlohmann::json json, bool gemma4) : FeatureExtractor(std::move(json)), gemma4_(gemma4) {
        const auto & c = config();
        const auto   number = [&](const char * key, double fallback) {
            const auto it = c.find(key);
            return it != c.end() && it->is_number() ? it->get<double>() : fallback;
        };
        const auto samples = [&](const char * count, const char * time, double ms) {
            return find_integer(c, { count }).value_or(static_cast<int64_t>(std::nearbyint(sampling_rate() * number(time, ms) / 1000)));
        };
        const int64_t length = samples("frame_length", "frame_length_ms", gemma4 ? 20 : 32), hop = samples("hop_length", "hop_length_ms", 10), mels = find_integer(c, { "feature_size" }).value_or(128);
        int64_t       fft    = 1;
        while (fft < length) fft *= 2;
        if (bool_or(c, "fft_overdrive", !gemma4)) fft *= 2;
        fft = find_integer(c, { "fft_length" }).value_or(fft);
        if (length < 2 || hop < 1 || mels < 1 || fft < length || fft > 1 << 20) throw Error("invalid configuration of the feature extractor of Gemma");
        length_ = static_cast<size_t>(length);
        hop_    = static_cast<size_t>(hop);
        mels_   = static_cast<size_t>(mels);
        floor_  = static_cast<float>(number("mel_floor", gemma4 ? 1e-3 : 1e-5));
        for (const char * key : { "per_bin_mean", "per_bin_stddev" }) {
            if (const auto it = c.find(key); it != c.end() && it->is_array() && it->size() == mels_) (key[8] == 'm' ? mean_ : deviation_) = it->get<std::vector<float>>();
        }
        math::SpectrogramOptions options;
        options.window       = math::hann_window(static_cast<int>(length));
        options.hop          = hop_;
        options.fft          = static_cast<size_t>(fft);
        options.filters      = math::htk_filter_bank(static_cast<int>(fft / 2 + 1), static_cast<int>(mels), number("min_frequency", gemma4 ? 0 : 125), number("max_frequency", gemma4 ? 8000 : 7600), sampling_rate());
        options.edge         = math::SpectrogramOptions::Edge::zero;
        options.before       = gemma4 ? length_ / 2 : 0;
        options.pre_emphasis = static_cast<float>(number("preemphasis", gemma4 ? 0 : 0.97));
        options.scale        = static_cast<float>(number("input_scale_factor", 1));
        options.magnitude = options.by_frame = true;
        mel_                                 = std::make_unique<math::MelSpectrogram>(options);
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions & options) const override {
        constexpr size_t kMost = 480000, kMultiple = 128;
        const size_t     count = options.truncation ? std::min(samples.size(), kMost) : samples.size(), before = gemma4_ ? length_ / 2 : 0;
        const size_t     total = (count + kMultiple - 1) / kMultiple * kMultiple;
        if (total + before < length_ + 1 || count == 0) throw Error("the audio is too short");
        const size_t frames = (total + before - length_ - 1) / hop_ + 1;
        Tensor       out  = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(frames), static_cast<int64_t>(mels_) });
        Tensor       mask(DType::boolean, { 1, static_cast<int64_t>(frames) });
        float *      x = out.as<float>();
        const auto & k = mel_->kernels();
        (*mel_)(samples.data(), count, total, frames, x);
        if (gemma4_) k.scale(x, out.count(), 0, 1, floor_);
        k.log(x, out.count(), gemma4_ ? std::numeric_limits<float>::min() : floor_, 1);
        for (size_t f = 0; f < frames; ++f) {
            for (size_t m = 0; m < mels_ && !mean_.empty(); ++m) x[f * mels_ + m] -= mean_[m];
            for (size_t m = 0; m < mels_ && !deviation_.empty(); ++m) x[f * mels_ + m] /= deviation_[m];
            const bool good = gemma4_ ? f * hop_ + length_ < before + count && f * hop_ + length_ >= before : f * hop_ < count;
            mask.as<uint8_t>()[f] = good;
            if (gemma4_ && !good) std::fill_n(x + f * mels_, mels_, 0.0f);
        }
        return { { "input_features", make_value(std::move(out)) }, { "input_features_mask", make_value(std::move(mask)) } };
    }

private:
    bool                                  gemma4_;
    size_t                                length_, hop_, mels_;
    float                                 floor_;
    std::vector<float>                    mean_, deviation_;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

// The number of tokens for images and audio is fixed.
class Gemma3nProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const std::string image = token("image_token", "<image_soft_token>");
        const std::string all   = "\n\n" + token("boi_token", "<start_of_image>") + repeat(image, integer({ "image_seq_length" }, 256)) + token("eoi_token", "<end_of_image>") + "\n\n";
        replace_each(prompt.text, image, images.size(), [&](size_t) { return all; });
    }

    void add_audios(const std::vector<Audio> & audios, Prompt & prompt, ValueMap & values) const override {
        values.merge(audio_batch(feature_extractor(), audios));
        const std::string audio = token("audio_token", "<audio_soft_token>");
        const std::string all   = "\n\n" + token("boa_token", "<start_of_audio>") + repeat(audio, integer({ "audio_seq_length" }, 188)) + token("eoa_token", "<end_of_audio>") + "\n\n";
        replace_each(prompt.text, audio, audios.size(), [&](size_t) { return all; });
    }
};

} // namespace

TFCPP_REGISTER(gemma3n_processor) {
    registry.add_feature_extractor("Gemma3nAudioFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<GemmaAudioFeatureExtractor>(c, false); });
    registry.add_feature_extractor("Gemma4AudioFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<GemmaAudioFeatureExtractor>(c, true); });
    registry.add_processor("Gemma3nProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Gemma3nProcessor>(c, std::move(parts)); });
}

} // namespace transformers
