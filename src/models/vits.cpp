#include "core/register.h"
#include "models/common/single_graph.h"
#include "models/common/text_to_audio.h"
#include "utils/json.h"

namespace transformers {

namespace {

// One graph from letters or phonemes to the waveform. The noise that it adds is its own, so `seed` changes nothing.
class Vits final : public TextToAudioModel {
public:
    explicit Vits(ModelContext & context) : graph_(context), sampling_rate_(context.config().value("sampling_rate", 16000)) {
        const auto tokenizer = context.json("tokenizer_config.json");
        needs_phonemes_      = bool_or(tokenizer, "phonemize", false) || bool_or(tokenizer, "is_uroman", false);
    }

    Prompt prompt(const std::string & text, const TextToAudio::Options & options) const override {
        if (needs_phonemes_ && !options.phonemize) throw Error("the model reads phonemes or romanized text: set phonemize, for example to a function of phonemizer.h");
        return TextToAudioModel::prompt(text, options);
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options &) override { return to_audio(*graph_.run(tokens).at("waveform"), sampling_rate_); }

private:
    SingleGraph graph_;
    int      sampling_rate_;
    bool     needs_phonemes_;
};

} // namespace

TFCPP_REGISTER(vits) {
    registry.add<TextToAudioModel>({
        "vits",
        [](const ModelContext & c) { return c.has_type({ "vits" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<Vits>(c); },
    });
}

} // namespace transformers
