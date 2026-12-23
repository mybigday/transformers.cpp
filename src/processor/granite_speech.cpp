#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "processor/multimodal_processor.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <memory>

namespace transformers {

namespace {

// Log-mel spectrogram, as torchaudio makes it, with two frames in each row: input_features [1, frames / 2, 2 * mels].
class GraniteSpeechFeatureExtractor final : public FeatureExtractor {
public:
    explicit GraniteSpeechFeatureExtractor(nlohmann::json json) : FeatureExtractor(std::move(json)) {
        const auto * mel    = find_object(config(), "melspec_kwargs");
        const auto   number = [&](const char * key, int64_t fallback) { return mel ? find_integer(*mel, { key }).value_or(fallback) : fallback; };
        const auto   fft = static_cast<int>(number("n_fft", 512)), length = static_cast<int>(number("win_length", 400)), mels = static_cast<int>(number("n_mels", 80));
        const auto   hop = number("hop_length", 160);
        if (fft < 2 || length < 2 || length > fft || mels < 1 || hop < 1) throw Error("invalid configuration of GraniteSpeechFeatureExtractor");
        window_ = std::max<int64_t>(1, find_integer(config(), { "projector_window_size" }).value_or(15));
        rate_   = std::max<int64_t>(1, find_integer(config(), { "projector_downsample_rate" }).value_or(5));
        hop_    = static_cast<size_t>(hop);
        mels_   = mels;

        math::SpectrogramOptions options;
        const auto               hann = math::hann_window(length);
        options.window.assign(static_cast<size_t>(fft), 0);
        std::copy(hann.begin(), hann.end(), options.window.begin() + (fft - length) / 2);
        options.hop      = hop_;
        options.before   = static_cast<size_t>(fft / 2);
        options.filters  = math::htk_filter_bank(fft / 2 + 1, mels, 0, sampling_rate() / 2.0, sampling_rate());
        options.by_frame = true;
        mel_             = std::make_unique<math::MelSpectrogram>(options);
    }

    // The features that the model makes of so many samples
    int64_t tokens(size_t samples) const {
        const auto rows = static_cast<int64_t>((samples / hop_ + 1) / 2);
        return (rows + window_ - 1) / window_ * (window_ / rate_);
    }

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        const size_t frames = samples.size() / hop_ + 1, used = frames / 2 * 2, row = static_cast<size_t>(mels_);
        if (used == 0) throw Error("the audio is too short");
        std::vector<float> all(frames * row); // the last one counts for the maximum also when it has no pair
        const auto &       k = mel_->kernels();
        (*mel_)(samples.data(), samples.size(), samples.size(), frames, all.data());
        const float highest = k.log(all.data(), all.size(), 1e-10f, 0.434294481903251828f); // log10
        k.scale(all.data(), all.size(), highest - 8, 0.25f, 1);
        Tensor out = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(used / 2), 2 * mels_ });
        std::copy_n(all.data(), used * row, out.as<float>());
        return { { "input_features", make_value(std::move(out)) } };
    }

private:
    size_t                                hop_;
    int64_t                               mels_, window_, rate_;
    std::unique_ptr<math::MelSpectrogram> mel_;
};

class GraniteSpeechProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_audios(const std::vector<Audio> & audios, Prompt & prompt, ValueMap & values) const override {
        const auto * extractor = dynamic_cast<const GraniteSpeechFeatureExtractor *>(&feature_extractor());
        if (!extractor) throw Error("GraniteSpeechProcessor needs the feature extractor of its model");
        // Shorter audio gets silence, and input_features_mask [audios, features] says which features are not of that.
        size_t longest = 0;
        for (const auto & audio : audios) longest = std::max(longest, audio.samples.size());
        std::vector<Audio> same = audios;
        const int64_t      most = extractor->tokens(longest);
        Tensor             mask(DType::boolean, { static_cast<int64_t>(audios.size()), most });
        for (size_t i = 0; i < same.size(); ++i) {
            std::fill_n(mask.as<uint8_t>() + static_cast<int64_t>(i) * most, extractor->tokens(audios[i].samples.size()), uint8_t(1));
            same[i].samples.resize(longest);
        }
        values.merge(audio_batch(*extractor, same));
        values["input_features_mask"] = make_value(std::move(mask));
        prompt.special_tokens         = false;
        const std::string audio       = token("audio_token", "<|audio|>");
        replace_each(prompt.text, audio, audios.size(), [&](size_t i) { return repeat(audio, extractor->tokens(audios[i].samples.size())); });
    }
};

} // namespace

TFCPP_REGISTER(granite_speech_processor) {
    registry.add_feature_extractor("GraniteSpeechFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<GraniteSpeechFeatureExtractor>(c); });
    registry.add_processor("GraniteSpeechProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<GraniteSpeechProcessor>(c, std::move(parts)); });
}

} // namespace transformers
