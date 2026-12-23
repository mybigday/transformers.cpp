#include "core/register.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "transformers/error.h"
#include "transformers/models.h"

namespace transformers {

namespace {

class AudioClassifier final : public Pipeline<AudioClassification> {
public:
    explicit AudioClassifier(ModelContext & context)
        : processor_(context.processor()), model_(context.load<AudioClassificationModel>()), labels_(context.config()) {}

    std::vector<Output> run_batch(const std::vector<Audio> & inputs, const Options & options) override {
        std::vector<Output> out;
        for (const auto & audio : inputs) {
            const Tensor logits = model_->logits(processor_->feature_extractor()(audio));
            out.push_back(best_labels(labels_, math::probabilities(logits.as<float>(), logits.count(), options.multi_label), options.top_k));
        }
        return out;
    }

private:
    std::shared_ptr<const Processor>          processor_;
    std::unique_ptr<AudioClassificationModel> model_;
    Labels                                    labels_;
};

class ZeroShotAudioClassifier final : public Pipeline<ZeroShotAudioClassification> {
public:
    explicit ZeroShotAudioClassifier(ModelContext & context)
        : tokenizer_(context.tokenizer()), processor_(context.processor()), model_(context.load<ZeroShotAudioClassificationModel>()) {}

    std::vector<Output> run_batch(const std::vector<Audio> & inputs, const Options & options) override {
        const ValueMap      tokens = encode_batch(*tokenizer_, sentences(options.labels, options.hypothesis_template));
        std::vector<Output> out;
        for (const auto & audio : inputs) {
            const Tensor logits = model_->logits(processor_->feature_extractor()(audio), tokens);
            if (logits.count() != options.labels.size()) throw Error("expected one logit for each label");
            out.push_back(best_labels(options.labels, math::softmax(logits.as<float>(), logits.count()), 0));
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>                  tokenizer_;
    std::shared_ptr<const Processor>                  processor_;
    std::unique_ptr<ZeroShotAudioClassificationModel> model_;
};

} // namespace

TFCPP_REGISTER(audio_classification) {
    registry.add<AudioClassification>({
        AudioClassificationModel::name,
        [](const ModelContext & c) { return c.supports<AudioClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<AudioClassifier>(c); },
    });
    registry.add<ZeroShotAudioClassification>({
        ZeroShotAudioClassificationModel::name,
        [](const ModelContext & c) { return c.supports<ZeroShotAudioClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<ZeroShotAudioClassifier>(c); },
    });
}

} // namespace transformers
