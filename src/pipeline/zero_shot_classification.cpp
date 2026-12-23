#include "core/register.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/string.h"

namespace transformers {

namespace {

// Whether "this text is about sports" follows from the text, for each label.
class EntailmentClassifier final : public Pipeline<ZeroShotClassification> {
public:
    explicit EntailmentClassifier(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<SequenceClassificationModel>()), labels_(context.config()) {}

    std::vector<Output> run_batch(const std::vector<std::string> & inputs, const Options & options) override {
        if (options.labels.empty()) throw Error("zero-shot-classification needs labels to choose from");
        if (options.hypothesis_template.find("{}") == std::string::npos) throw Error("the hypothesis_template has no {} for the label");
        EncodeOptions encode;
        encode.truncation.max_length = tokenizer_->max_length();
        encode.truncation.strategy   = Truncation::Strategy::only_first; // the label is never cut

        std::vector<Output> out;
        for (const auto & text : inputs) {
            const bool         alone = options.multi_label || options.labels.size() == 1;
            std::vector<float> scores;
            for (const auto & label : options.labels) { // one by one, as padding would change the numbers of quantized models
                const Tensor logits = model_->logits(make_batch(*tokenizer_, { tokenizer_->encode(text, replace_text(options.hypothesis_template, "{}", label), encode) }));
                const size_t count  = logits.count();
                const size_t yes    = labels_.find("entailment").value_or(count - 1);
                const auto   not_it = labels_.find("contradiction");
                const size_t no     = not_it ? *not_it : labels_.find("not_entailment").value_or(yes == 0 ? count - 1 : 0);
                if (count < 2 || yes >= count || no >= count) throw Error("the model does not say whether one text follows from another");
                const float * x = logits.as<float>();
                scores.push_back(alone ? math::sigmoid(x[yes] - x[no]) : x[yes]); // the softmax of these two
            }
            if (!alone) scores = math::softmax(scores.data(), scores.size());
            out.push_back(best_labels(options.labels, scores, 0));
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>             tokenizer_;
    std::unique_ptr<SequenceClassificationModel> model_;
    Labels                                       labels_;
};

} // namespace

TFCPP_REGISTER(zero_shot_classification) {
    registry.add<ZeroShotClassification>({
        SequenceClassificationModel::name,
        [](const ModelContext & c) { return c.supports<SequenceClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<EntailmentClassifier>(c); },
    });
}

} // namespace transformers
