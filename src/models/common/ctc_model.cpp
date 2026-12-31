#include "models/common/ctc_model.h"

#include "math/kernels.h"
#include "models/common/check_speech_options.h"
#include "transformers/error.h"
#include "utils/json.h"

#include <cmath>

namespace transformers {

class CtcModel::CtcStream final : public Stream {
public:
    CtcStream(const CtcModel & model, ValueMap inputs, size_t tags, std::function<std::string(int64_t)> language_of)
        : model_(model), inputs_(std::move(inputs)), tags_(tags), language_of_(std::move(language_of)), last_(model.blank_) {}

    size_t encode(const ValueMap & features) override {
        ValueMap values = features;
        model_.prepare(values);
        values.insert(inputs_.begin(), inputs_.end());
        logits_ = to_float(*model_.graphs_->run("model", values, { "logits" }).at("logits"));
        if (logits_.shape().size() != 3 || logits_.shape()[0] != 1 || logits_.shape()[1] < static_cast<int64_t>(tags_)) throw Error("the model returned logits of an unknown shape");
        if (language_of_) language_ = language_of_(best(0));
        language_of_ = nullptr; // it is that of the first window
        return static_cast<size_t>(logits_.shape()[1]) - tags_;
    }

    void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
        for (size_t t = begin; t < end; ++t) {
            const int64_t id = best(tags_ + t);
            if (id != model_.blank_ && id == last_) {
                if (!tokens.empty()) tokens.back().end = clock.at(t + 1);
            } else if (id != model_.blank_) {
                tokens.push_back({ id, clock.at(t), clock.at(t + 1) });
            }
            last_ = id;
        }
    }

    std::string language() const override { return language_; }

private:
    int64_t best(size_t row) const {
        const auto    size = static_cast<size_t>(logits_.shape()[2]);
        const float * x    = logits_.as<float>() + row * size;
        const size_t  id   = math::available_kernels().front()->argmax(x, size);
        if (std::isnan(x[id])) throw Error("the model (" + model_.name_ + ") returned NaN");
        return static_cast<int64_t>(id);
    }

    const CtcModel &                    model_;
    ValueMap                            inputs_;
    size_t                              tags_;
    std::function<std::string(int64_t)> language_of_;
    std::string                         language_;
    Tensor                              logits_;
    int64_t                             last_;
};

CtcModel::CtcModel(ModelContext & context) : graphs_(context.model({ { "model", "model" } })), name_(context.model_type()) {
    blank_ = find_integer(context.config(), { "blank_id", "blank_token_id", "pad_token_id" }).value_or(0);
}

std::unique_ptr<AlignedSpeechModel::Stream> CtcModel::begin(const AutomaticSpeechRecognition::Options & options) {
    check_only_transcribes(options, name_);
    check_no_search(options, name_);
    return begin(ValueMap());
}

std::unique_ptr<AlignedSpeechModel::Stream> CtcModel::begin(ValueMap inputs, size_t tags, std::function<std::string(int64_t)> language_of) const {
    return std::make_unique<CtcStream>(*this, std::move(inputs), tags, std::move(language_of));
}

} // namespace transformers
