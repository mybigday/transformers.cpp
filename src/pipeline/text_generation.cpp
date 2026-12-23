#include "core/register.h"
#include "pipeline/common/generated_text.h"
#include "pipeline/common/message_media.h"
#include "transformers/error.h"
#include "transformers/models.h"

namespace transformers {

namespace {

// The template would write the tokens of an image, but nothing would take their place.
void check_only_text(const Prompt & prompt) {
    if (!prompt.chat_options) return;
    const auto messages = nlohmann::json::parse(prompt.text, nullptr, false);
    if (!messages.is_array()) return;
    for (const auto & message : messages) {
        const auto content = message.is_object() ? message.find("content") : message.end();
        if (!message.is_object() || content == message.end() || !content->is_array()) continue;
        for (const auto & part : *content) {
            const std::string media = media_of(part);
            if (!media.empty()) throw Error("text-generation only reads text, but a message has a part with " + media + ": use image-text-to-text or any-to-any");
        }
    }
}

class TextGenerator final : public Pipeline<TextGeneration> {
public:
    explicit TextGenerator(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<CausalLanguageModel>()), defaults_(with_end_token(model_->defaults(), *tokenizer_)), chats_(context, tokenizer_) {}

    std::vector<Output> run_batch(const std::vector<Prompt> & inputs, const Options & options) override {
        std::vector<std::vector<int64_t>> prompts;
        std::vector<std::optional<Chat>>  chats;
        for (const auto & input : inputs) {
            check_only_text(input);
            EncodeOptions encode;
            encode.add_special_tokens = !input.chat_options; // the template has them
            const std::string text = prompt_text(input, *tokenizer_);
            prompts.push_back(tokenizer_->encode(text, std::nullopt, encode).ids);
            chats.push_back(chats_.read(input, text, options));
        }
        return generate_texts(model_->decoder(), tokenizer_, prompts, chats, defaults_, options);
    }

private:
    std::shared_ptr<const Tokenizer>     tokenizer_;
    std::unique_ptr<CausalLanguageModel> model_;
    GenerationOptions                    defaults_;
    ChatReader                           chats_;
};

} // namespace

TFCPP_REGISTER(text_generation) {
    registry.add<TextGeneration>({
        CausalLanguageModel::name,
        [](const ModelContext & c) { return c.supports<CausalLanguageModel>(); },
        [](ModelContext & c) { return std::make_unique<TextGenerator>(c); },
    });
}

} // namespace transformers
