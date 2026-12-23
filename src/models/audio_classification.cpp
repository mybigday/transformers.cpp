#include "core/register.h"
#include "models/common/single_graph.h"

namespace transformers {

namespace {

class AudioClassifier final : public AudioClassificationModel {
public:
    explicit AudioClassifier(ModelContext & context) : graph_(context) {}
    Tensor logits(const ValueMap & features) override { return graph_.run(features, { "logits" }); }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(audio_classification_models) {
    registry.add<AudioClassificationModel>({
        "audio classification",
        [](const ModelContext & c) {
            const bool speech = c.has_type({ "hubert", "unispeech", "unispeech-sat", "wav2vec2", "wav2vec2-bert", "wavlm", "whisper" });
            return c.has_graph("model") && (c.has_architecture("ForAudioClassification") || (speech && c.has_architecture("ForSequenceClassification")));
        },
        [](ModelContext & c) { return std::make_unique<AudioClassifier>(c); },
    });
}

} // namespace transformers
