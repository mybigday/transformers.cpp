#include "core/register.h"
#include "models/common/single_graph.h"
#include "models/common/text_to_audio.h"

#include <algorithm>

namespace transformers {

namespace {

// StyleTTS 2, such as Kokoro: one graph from phonemes to the waveform. A voice is a table with a style for each number of
// tokens.
class StyleTextToSpeech2 final : public TextToAudioModel {
public:
    explicit StyleTextToSpeech2(ModelContext & context) : graph_(context), sampling_rate_(context.config().value("sampling_rate", 24000)) {}

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & options) override {
        constexpr int64_t kSize  = 256;
        const Tensor      voice  = speaker_embeddings(options, { -1, kSize })->to_cpu();
        const int64_t     count  = tokens.at("input_ids")->shape()[1] - 2; // without the token at each end
        const int64_t     row    = std::clamp<int64_t>(count, 0, voice.shape()[0] - 1);
        const float *     style  = voice.as<float>() + row * kSize;
        ValueMap          values = tokens;
        values["style"]          = make_value(Tensor::from(DType::f32, { 1, kSize }, std::vector<float>(style, style + kSize)));
        values["speed"]          = make_value(Tensor::from(DType::f32, { 1 }, std::vector<float>{ static_cast<float>(options.speed.value_or(1)) }));
        return to_audio(*graph_.run(values).at("waveform"), sampling_rate_);
    }

private:
    SingleGraph graph_;
    int      sampling_rate_;
};

} // namespace

TFCPP_REGISTER(style_text_to_speech_2) {
    registry.add<TextToAudioModel>({
        "style_text_to_speech_2",
        [](const ModelContext & c) { return c.has_type({ "style_text_to_speech_2" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<StyleTextToSpeech2>(c); },
    });
}

} // namespace transformers
