#include "core/register.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "transformers/error.h"
#include "transformers/models.h"

namespace transformers {

namespace {

class ZeroShotImageClassifier final : public Pipeline<ZeroShotImageClassification> {
public:
    explicit ZeroShotImageClassifier(ModelContext & context)
        : tokenizer_(context.tokenizer()), processor_(context.processor()), model_(context.load<ZeroShotImageClassificationModel>()) {}

    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options & options) override {
        const ValueMap      tokens = encode_batch(*tokenizer_, sentences(options.labels, options.hypothesis_template), model_->text_length());
        std::vector<Output> out;
        for (const auto & image : inputs) {
            const Tensor logits = model_->logits(processor_->image_processor()({ image }), tokens);
            if (logits.count() != options.labels.size()) throw Error("expected one logit for each label");
            const float *      x = logits.as<float>();
            std::vector<float> scores = model_->independent() ? math::probabilities(x, logits.count(), true) : math::softmax(x, logits.count());
            out.push_back(best_labels(options.labels, scores, 0));
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>                  tokenizer_;
    std::shared_ptr<const Processor>                  processor_;
    std::unique_ptr<ZeroShotImageClassificationModel> model_;
};

} // namespace

TFCPP_REGISTER(zero_shot_image_classification) {
    registry.add<ZeroShotImageClassification>({
        ZeroShotImageClassificationModel::name,
        [](const ModelContext & c) { return c.supports<ZeroShotImageClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<ZeroShotImageClassifier>(c); },
    });
}

} // namespace transformers
