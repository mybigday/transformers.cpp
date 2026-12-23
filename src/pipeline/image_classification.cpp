#include "core/register.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "transformers/models.h"
#include "utils/json.h"

namespace transformers {

namespace {

class ImageClassifier final : public Pipeline<ImageClassification> {
public:
    explicit ImageClassifier(ModelContext & context)
        : processor_(context.processor()), model_(context.load<ImageClassificationModel>()), labels_(context.config()),
          multi_label_(string_or(context.config(), "problem_type") == "multi_label_classification") {}

    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options & options) override {
        std::vector<Output> out;
        for (const auto & image : inputs) {
            const Tensor logits = model_->logits(processor_->image_processor()({ image }));
            out.push_back(best_labels(labels_, math::probabilities(logits.as<float>(), logits.count(), multi_label_), options.top_k));
        }
        return out;
    }

private:
    std::shared_ptr<const Processor>          processor_;
    std::unique_ptr<ImageClassificationModel> model_;
    Labels                                    labels_;
    bool                                      multi_label_;
};

} // namespace

TFCPP_REGISTER(image_classification) {
    registry.add<ImageClassification>({
        ImageClassificationModel::name,
        [](const ModelContext & c) { return c.supports<ImageClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<ImageClassifier>(c); },
    });
}

} // namespace transformers
