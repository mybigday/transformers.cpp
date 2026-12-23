#include "core/register.h"
#include "pipeline/common/generated_text.h"
#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers {

namespace {

class ImageToTextGenerator final : public Pipeline<ImageToText> {
public:
    explicit ImageToTextGenerator(ModelContext & context) : tokenizer_(context.tokenizer()), processor_(context.processor()), model_(context.load<VisionSeq2SeqModel>()) {}

    std::vector<Output> run_all(const std::vector<Image> & inputs, const Options & options) override {
        const GenerationOptions all = options.with_defaults(with_end_token(model_->defaults(), *tokenizer_));
        std::vector<Output>     out;
        for (size_t i = 0; i < inputs.size(); ++i) {
            std::function<bool(const std::string &)> on_text;
            if (options.on_text) on_text = [&](const std::string & text) { return options.on_text(i, text); };
            out.push_back(until_stopped([&] { return generate_text(*model_, tokenizer_, { model_->start() }, all, model_->encode(processor_->image_processor()({ inputs[i] })), on_text); }));
            out.back().text = trim(out.back().text);
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>    tokenizer_;
    std::shared_ptr<const Processor>    processor_;
    std::unique_ptr<VisionSeq2SeqModel> model_;
};

// Donut, which has tokens for the question and the answer
class DocumentReader final : public Pipeline<DocumentQuestionAnswering> {
public:
    explicit DocumentReader(ModelContext & context) : tokenizer_(context.tokenizer()), processor_(context.processor()), model_(context.load<VisionSeq2SeqModel>()) {
        for (const char * token : { "<s_docvqa>", "<s_question>", "</s_question>", "<s_answer>", "</s_answer>" }) {
            if (!tokenizer_->token_to_id(token)) throw Error("the model is not for questions about documents: it has no token " + std::string(token));
        }
    }

    std::vector<Output> run_all(const std::vector<Input> & inputs, const Options & options) override {
        GenerationOptions defaults = with_end_token(model_->defaults(), *tokenizer_);
        if (!options.max_new_tokens) defaults.max_new_tokens = 256;
        const GenerationOptions all = options.with_defaults(defaults);
        const int64_t           end = *tokenizer_->token_to_id("</s_answer>");
        std::vector<Output>     out;
        for (const auto & input : inputs) {
            EncodeOptions encode;
            encode.add_special_tokens   = false;
            std::vector<int64_t> prompt = tokenizer_->encode("<s_docvqa><s_question>" + input.question + "</s_question><s_answer>", std::nullopt, encode).ids;
            if (!model_->prompt_replaces_start()) prompt.insert(prompt.begin(), model_->start());
            const auto ids = until_stopped([&] { return generate_text(*model_, tokenizer_, std::move(prompt), all, model_->encode(processor_->image_processor()({ input.image })), {}); });
            const auto at  = std::find(ids.ids.begin(), ids.ids.end(), end);
            out.push_back({ trim(tokenizer_->decode({ ids.ids.begin(), at })), ids.finish });
        }
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>    tokenizer_;
    std::shared_ptr<const Processor>    processor_;
    std::unique_ptr<VisionSeq2SeqModel> model_;
};

} // namespace

TFCPP_REGISTER(image_to_text) {
    registry.add<ImageToText>({
        VisionSeq2SeqModel::name,
        [](const ModelContext & c) { return c.supports<VisionSeq2SeqModel>(); },
        [](ModelContext & c) { return std::make_unique<ImageToTextGenerator>(c); },
    });
    registry.add<DocumentQuestionAnswering>({
        VisionSeq2SeqModel::name,
        [](const ModelContext & c) { return c.supports<VisionSeq2SeqModel>(); },
        [](ModelContext & c) { return std::make_unique<DocumentReader>(c); },
    });
}

} // namespace transformers
