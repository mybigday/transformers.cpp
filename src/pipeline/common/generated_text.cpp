#include "pipeline/common/generated_text.h"

#include "models/common/default_response_template.h"
#include "transformers/error.h"
#include "utils/json.h"
#include "utils/stop_strings.h"

#include <algorithm>

namespace transformers {

GenerationOptions with_end_token(GenerationOptions options, const Tokenizer & tokenizer) {
    if (options.eos_token_id) return options;
    const auto token = tokenizer.special_token("eos_token");
    if (const auto id = token ? tokenizer.token_to_id(*token) : std::nullopt) options.eos_token_id = { *id };
    return options;
}

Text2TextGeneration::Output generate_text(const ConditionalGenerationModel & model, const std::shared_ptr<const Tokenizer> & tokenizer, std::vector<int64_t> prompt, const GenerationOptions & options, ValueMap context,
                                          const std::function<bool(const std::string & text)> & on_text) {
    DecodeStream stream(*tokenizer);
    const auto   show   = [&](const std::string & text) { return text.empty() || !on_text || on_text(text); };
    const auto   result = generate(model.decoder(), { std::move(prompt) }, options, [&](size_t, int64_t id) -> std::optional<FinishReason> {
        if (!on_text || show(stream.step(id))) return std::nullopt;
        return FinishReason::cancelled;
    }, tokenizer, nullptr, std::move(context)).at(0);

    Text2TextGeneration::Output out;
    out.text   = tokenizer->decode(result.ids);
    out.ids    = result.ids;
    out.finish = result.finish;
    if (out.finish != FinishReason::cancelled) show(stream.finish());
    return out;
}

std::string prompt_text(const Prompt & prompt, const Tokenizer & tokenizer) {
    if (!prompt.chat_options) return prompt.text;
    ChatOptions chat           = *prompt.chat_options;
    chat.add_generation_prompt = !chat.continue_final_message;
    return tokenizer.apply_chat_template(prompt.text, chat);
}

namespace {

// The text of one output as it is made, until a stop string.
class TextStream {
public:
    TextStream(const Tokenizer & tokenizer, const std::vector<int64_t> & prompt, const std::vector<std::string> & stops) : decode_(tokenizer), stops_(stops) {
        // The text of a token can depend on those before it, such as whether it begins with a space.
        for (size_t i = prompt.size() - std::min<size_t>(prompt.size(), 8); i < prompt.size(); ++i) decode_.step(prompt[i]);
    }

    std::string add(int64_t id) { return stops_.release(decode_.step(id), false); }
    std::string finish() { return stops_.release(decode_.finish(), true); }
    bool        stopped() const { return stops_.stopped(); }

private:
    DecodeStream decode_;
    StopStrings  stops_;
};

// The message of one output as it is made.
class MessageStream {
public:
    using OnEvent = std::function<bool(const ResponseEvent &)>;

    MessageStream(const Chat & chat, const std::vector<std::string> & stops, OnEvent on_event) : error_(chat.error), on_event_(std::move(on_event)) {
        if (!chat.response_template) {
            show(chat.begun);
            return;
        }
        read([&] {
            parser_.emplace(chat.response_template, chat.prompt, chat.tools, stops);
            return parser_->initial_events();
        });
    }

    // `text` is that of the token. False when the application ends it.
    bool add(int64_t id, const std::string & text) {
        if (parser_) {
            if (error_.empty()) read([&] { return parser_->feed(std::vector<int64_t>{ id }); });
        } else {
            show(text);
        }
        return !cancelled_;
    }

    void finish(const std::string & text, TextGeneration::Output & out) {
        if (parser_) {
            if (error_.empty()) read([&] { return parser_->finish(); });
            out.message = parser_->message();
        } else {
            show(text);
            nlohmann::ordered_json message{ { "role", "assistant" }, { "content", content_ } };
            if (open_) tell({ ResponseEvent::Type::close, "content", {}, false, message["content"].dump() });
            out.message = message.dump();
        }
        out.message_error = error_;
    }

private:
    template <class F> void read(F && f) {
        try {
            for (const auto & event : f()) tell(event);
        } catch (const Error & e) {
            error_ = e.what(); // the text and the fields before it are still of use
        }
    }

    // Without a response template
    void show(const std::string & text) {
        if (text.empty()) return;
        if (!open_) tell({ ResponseEvent::Type::open, "content", {}, false, {} });
        open_ = true;
        content_ += text;
        tell({ ResponseEvent::Type::chunk, "content", text, false, {} });
    }

    void tell(const ResponseEvent & event) { cancelled_ = cancelled_ || (on_event_ && !on_event_(event)); }

    std::optional<ResponseParser> parser_;
    std::string                   error_, content_;
    OnEvent                       on_event_;
    bool                          open_ = false, cancelled_ = false;
};

} // namespace

ChatReader::ChatReader(const ModelContext & context, std::shared_ptr<const Tokenizer> tokenizer) : tokenizer_(std::move(tokenizer)) {
    const std::string config = tokenizer_->response_template().value_or(default_response_template(context));
    if (config.empty()) return;
    try {
        default_ = ResponseTemplate::from_json(config, tokenizer_);
    } catch (const Error & e) { // the model can do all else
        error_ = e.what();
    }
}

std::optional<Chat> ChatReader::read(const Prompt & prompt, const std::string & text, const TextGeneration::Options & options) const {
    if (!prompt.chat_options) return std::nullopt;
    Chat out;
    out.tools             = prompt.chat_options->tools;
    out.response_template = options.response_template.empty() ? default_ : ResponseTemplate::from_json(options.response_template, tokenizer_);
    if (out.response_template) {
        out.prompt = text;
        return out;
    }
    out.error = error_;
    if (prompt.chat_options->continue_final_message) {
        const auto messages = nlohmann::json::parse(prompt.text);
        out.begun           = string_or(messages.back(), "content");
    }
    return out;
}

std::vector<TextGeneration::Output> generate_texts(const Decoder & decoder, const std::shared_ptr<const Tokenizer> & tokenizer, const std::vector<std::vector<int64_t>> & prompts, const std::vector<std::optional<Chat>> & chats,
                                                   const GenerationOptions & defaults, const TextGeneration::Options & options, ValueMap context, size_t first) {
    std::vector<TextStream>                   streams;
    std::vector<std::optional<MessageStream>> messages(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
        streams.emplace_back(*tokenizer, prompts[i], options.stop_strings);
        MessageStream::OnEvent on_event;
        if (options.on_event) on_event = [&options, input = first + i](const ResponseEvent & event) { return options.on_event(input, event); };
        if (chats[i]) messages[i].emplace(*chats[i], options.stop_strings, std::move(on_event));
    }
    std::vector<TextGeneration::Output> out(prompts.size());
    const auto                          emit = [&](size_t i, int64_t id, std::string text) {
        out[i].text += text;
        return !options.on_token || options.on_token({ first + i, id, std::move(text) });
    };
    const auto results = generate(decoder, prompts, options.with_defaults(defaults), [&](size_t i, int64_t id) -> std::optional<FinishReason> {
        std::string text  = streams[i].add(id);
        const bool  going = !messages[i] || messages[i]->add(id, text);
        if (!emit(i, id, std::move(text)) || !going) return FinishReason::cancelled;
        if (streams[i].stopped()) return FinishReason::stop;
        return std::nullopt;
    }, tokenizer, options.cache.get(), std::move(context));
    for (size_t i = 0; i < prompts.size(); ++i) {
        out[i].ids           = results[i].ids;
        out[i].finish        = results[i].finish;
        out[i].prompt_tokens = prompts[i].size();
        std::string rest     = streams[i].finish();
        if (out[i].finish == FinishReason::cancelled) rest.clear();
        if (messages[i]) messages[i]->finish(rest, out[i]);
        if (!rest.empty()) emit(i, out[i].ids.back(), rest);
        if (streams[i].stopped()) out[i].finish = FinishReason::stop;
    }
    return out;
}

} // namespace transformers
