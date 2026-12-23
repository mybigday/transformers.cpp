#include "core/register.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/json.h"

namespace transformers {

namespace {

class TextClassifier final : public Pipeline<TextClassification> {
public:
    explicit TextClassifier(ModelContext & context)
        : tokenizer_(context.tokenizer()), model_(context.load<SequenceClassificationModel>()), labels_(context.config()),
          multi_label_(string_or(context.config(), "problem_type") == "multi_label_classification") {}

    std::vector<Output> run_batch(const std::vector<TextInput> & inputs, const Options & options) override {
        if (inputs.empty()) return {};
        const Tensor logits = model_->logits(encode_batch(*tokenizer_, inputs));
        if (logits.shape().size() != 2) throw Error("expected one row of logits for each text");
        const auto count = static_cast<size_t>(logits.shape()[1]);

        std::vector<Output> out;
        for (size_t row = 0; row < inputs.size(); ++row) {
            const float * x = logits.as<float>() + row * count;
            out.push_back(best_labels(labels_, math::probabilities(x, count, multi_label_), options.top_k));
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>             tokenizer_;
    std::unique_ptr<SequenceClassificationModel> model_;
    Labels                                       labels_;
    bool                                         multi_label_;
};

} // namespace

TFCPP_REGISTER(text_classification) {
    registry.add<TextClassification>({
        SequenceClassificationModel::name,
        [](const ModelContext & c) { return c.supports<SequenceClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<TextClassifier>(c); },
    });
}

} // namespace transformers
