#pragma once

#include "transformers/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/// @file
/// Turns what a model writes in a chat back into a message: the answer, the reasoning before it, and calls of tools. It is the
/// opposite of a chat template, and works for any model that has a response template, or with one that is given here.
/// https://huggingface.co/docs/transformers/chat_response_parsing describes them.
///
/// The pipelines do this by themselves; see TextGeneration::Output::message (tasks.h).
namespace transformers {

/// How the answers of a model look. Make one for a model, and use it for all of its answers.
class ResponseTemplate {
public:
    /// `json` is what tokenizer_config.json has as "response_template"; Tokenizer::response_template() returns it.
    ///
    /// With a tokenizer, parsers read token ids. This is better than text: "<|end|>" ends a message only when the model writes
    /// that token, and not when it writes about it.
    static std::shared_ptr<const ResponseTemplate> from_json(const std::string & json, std::shared_ptr<const Tokenizer> tokenizer = nullptr);

    virtual ~ResponseTemplate() = default;
};

/// What happens in a message while it is written. A message has fields, such as "content", "reasoning_content" and
/// "tool_calls".
struct ResponseEvent {
    enum class Type { open, chunk, close };

    Type        type;
    std::string field;
    std::string text;          ///< of `chunk`: what is new
    bool        dirty = false; ///< of `chunk`: `text` is not to be shown as it is, like the JSON of a tool call
    std::string value;         ///< of `close`: all of it, as JSON; for a field that is a list, one item
};

/// Reads one answer.
class ResponseParser {
public:
    /// `prompt` is what the model was given, because chat templates often begin the answer, for example with "<think>".
    /// `tools` is the JSON array that the chat template had; the arguments of calls get the types that it says. The answer ends
    /// before the first of `stop_strings`.
    ResponseParser(std::shared_ptr<const ResponseTemplate> response_template, const std::vector<int64_t> & prompt, const std::string & tools = {}, std::vector<std::string> stop_strings = {});
    ResponseParser(std::shared_ptr<const ResponseTemplate> response_template, const std::string & prompt, const std::string & tools = {}, std::vector<std::string> stop_strings = {});
    ResponseParser(ResponseParser &&) noexcept;
    ResponseParser & operator=(ResponseParser &&) noexcept;
    ~ResponseParser();

    /// What the prompt has already begun.
    const std::vector<ResponseEvent> & initial_events() const;

    /// More of the answer: ids when the template has a tokenizer, else text. Throws when a field cannot be read, for example
    /// because the JSON of a tool call is wrong; message() still has the fields before it.
    std::vector<ResponseEvent> feed(const std::vector<int64_t> & ids);
    std::vector<ResponseEvent> feed(const std::string & text);

    /// The answer is over: ends the fields that are open.
    std::vector<ResponseEvent> finish();

    /// The fields that are complete, as a JSON object, for example {"role": "assistant", "content": "Hello"}. After finish() it is
    /// the message, which can be added to the chat.
    std::string message() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// The message of a whole answer.
std::string parse_response(std::shared_ptr<const ResponseTemplate> response_template, const std::vector<int64_t> & answer, const std::vector<int64_t> & prompt, const std::string & tools = {});
std::string parse_response(std::shared_ptr<const ResponseTemplate> response_template, const std::string & answer, const std::string & prompt, const std::string & tools = {});

} // namespace transformers
