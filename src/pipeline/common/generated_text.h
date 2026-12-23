#pragma once

#include "transformers/models.h"

#include <functional>

namespace transformers {

// With the end token of the tokenizer when the model does not name one.
GenerationOptions with_end_token(GenerationOptions options, const Tokenizer & tokenizer);

// What `make` returns, or an output that says that it was stopped before there was any text.
template <class F> auto until_stopped(F && make) -> decltype(make()) {
    try {
        throw_if_stopped();
        return make();
    } catch (const Cancelled &) {
        decltype(make()) out;
        out.finish = FinishReason::cancelled;
        return out;
    }
}

// Writes one text about what the encoder has read. `on_text` can be empty.
Text2TextGeneration::Output generate_text(const ConditionalGenerationModel & model, const std::shared_ptr<const Tokenizer> & tokenizer, std::vector<int64_t> prompt, const GenerationOptions & options, ValueMap context,
                                          const std::function<bool(const std::string & text)> & on_text);

// The text of a prompt, after the chat template when it is a chat
std::string prompt_text(const Prompt & prompt, const Tokenizer & tokenizer);

// What is needed to read the message that answers a chat
struct Chat {
    std::shared_ptr<const ResponseTemplate> response_template; // null: all is content
    std::string                             prompt, tools;
    std::string                             begun; // without a response template: the content that the answer continues
    std::string                             error;
};

// Knows how the model answers chats.
class ChatReader {
public:
    ChatReader(const ModelContext & context, std::shared_ptr<const Tokenizer> tokenizer);

    // `text` is prompt_text(prompt). None when it is not a chat.
    std::optional<Chat> read(const Prompt & prompt, const std::string & text, const TextGeneration::Options & options) const;

private:
    std::shared_ptr<const Tokenizer>        tokenizer_;
    std::shared_ptr<const ResponseTemplate> default_;
    std::string                             error_;
};

// Continues prompts, with stop strings, messages, and tokens as they come. `chats` has one for each prompt. `first` is the number
// of the first prompt in the call of the user.
std::vector<TextGeneration::Output> generate_texts(const Decoder & decoder, const std::shared_ptr<const Tokenizer> & tokenizer, const std::vector<std::vector<int64_t>> & prompts, const std::vector<std::optional<Chat>> & chats,
                                                   const GenerationOptions & defaults, const TextGeneration::Options & options, ValueMap context = {}, size_t first = 0);

} // namespace transformers
