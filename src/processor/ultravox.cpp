#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "transformers/error.h"
#include "transformers/registry.h"

#include <algorithm>
#include <cmath>

// Language models that hear through the encoder of Whisper
namespace transformers {

namespace {

class UltravoxProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_audios(const std::vector<Audio> & audios, Prompt & prompt, ValueMap & values) const override {
        if (audios.size() != 1) throw Error("the model takes one audio");
        const auto &   audio  = audios[0];
        const auto     count  = static_cast<int64_t>(audio.samples.size());
        const int64_t  frame  = integer({ "encoder_ds_factor" }, 320), stack = integer({ "stack_factor" }, 8);
        FeatureOptions options;
        options.padding = false;
        if (frame < 1 || stack < 1) throw Error("invalid configuration of UltravoxProcessor");
        if (count > feature_extractor().config().value("n_samples", int64_t(480000))) throw Error("the model hears up to 30 seconds");
        values["audio_values"]   = feature_extractor()(audio, options).at("input_features");
        const auto    frames     = static_cast<int64_t>(std::floor(static_cast<double>(count) / static_cast<double>(frame) + 1e-4 + 0.5));
        const auto    name       = token("audio_placeholder", "<|audio|>");
        const int64_t tokens     = 1 + (frames + stack - 1) / stack;
        prompt.special_tokens    = false;
        replace_each(prompt.text, name, 1, [&](size_t) { return repeat(name, tokens); });
    }
};

// Hears any length, in windows of 30 seconds
class VoxtralProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_audios(const std::vector<Audio> & audios, Prompt & prompt, ValueMap & values) const override {
        const auto           window = static_cast<size_t>(feature_extractor().config().value("n_samples", 480000));
        std::vector<Audio>   parts;
        std::vector<int64_t> counts;
        for (const auto & audio : audios) {
            if (audio.samples.empty()) throw Error("the audio is empty");
            counts.push_back(0);
            for (size_t at = 0; at < audio.samples.size(); at += window, ++counts.back()) {
                const auto begin = audio.samples.begin() + static_cast<std::ptrdiff_t>(at);
                parts.push_back({ { begin, begin + static_cast<std::ptrdiff_t>(std::min(window, audio.samples.size() - at)) }, audio.sampling_rate });
            }
        }
        values["audio_values"] = audio_batch(feature_extractor(), parts).at("input_features");
        prompt.special_tokens  = false;
        replace_each(prompt.text, "[AUDIO]", audios.size(), [&](size_t i) { return "[BEGIN_AUDIO]" + repeat("[AUDIO]", 375 * counts[i]); });
    }
};

} // namespace

TFCPP_REGISTER(ultravox_processor) {
    registry.add_processor("UltravoxProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<UltravoxProcessor>(c, std::move(parts)); });
    registry.add_processor("VoxtralProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<VoxtralProcessor>(c, std::move(parts)); });
}

} // namespace transformers
