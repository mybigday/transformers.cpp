#include "models/decision/prompt_templates.h"

#include <algorithm>

namespace transformers::decision {

std::string template_of(const Tokenizer & tokenizer, const char * usual) { return tokenizer.chat_template("systemone").value_or(usual); }

std::string render(const Tokenizer & tokenizer, const std::string & source, const Json & state, const Question & q, const std::vector<std::string> & labels) {
    Json options = Json::array();
    for (size_t i = 0; i < q.options.size(); ++i) {
        const auto & o = q.options[i];
        Json         option{ { "key", o.key }, { "description", o.description ? Json(*o.description) : Json() } };
        if (!labels.empty()) option["label"] = labels.at(i);
        options.push_back(std::move(option));
    }
    // With labels, yes comes first.
    if (!labels.empty() && q.type == Type::noul) std::reverse(options.begin(), options.end());
    ChatOptions chat;
    chat.chat_template = source;
    chat.variables     = Json{ { "id", q.name }, { "type", name_of(q.type) }, { "instructions", q.instructions }, { "state", state }, { "options", options }, { "images", Json::array() }, { "audio", false },
                           { "sep", kSeparator }, { "mark_state", kState }, { "mark_question", kInstructions }, { "mark_option", kOption } }.dump();
    return tokenizer.apply_chat_template("[]", chat);
}

std::vector<std::string> split(const std::string & prompt) {
    const std::string        separator = kSeparator;
    std::vector<std::string> out;
    for (size_t at = 0;;) {
        const size_t end = prompt.find(separator, at);
        out.push_back(prompt.substr(at, end == std::string::npos ? end : end - at));
        if (end == std::string::npos) return out;
        at = end + separator.size();
    }
}

Ids encode_parts(const Tokenizer & tokenizer, const std::string & prompt) {
    Ids out;
    for (const auto & part : split(prompt)) append(out, encode(tokenizer, part));
    return out;
}

} // namespace transformers::decision
