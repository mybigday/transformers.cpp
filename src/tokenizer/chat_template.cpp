#include "tokenizer/chat_template.h"

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json.h"
#include "utils/string.h"
#include "utils/unicode.h"
#include "transformers/error.h"

#include <algorithm>

namespace transformers::tokenizer {

namespace {

const std::string & choose(const Tokenizer::ChatTemplates & templates, const ChatOptions & options) {
    if (!options.chat_template.empty()) {
        const auto it = templates.find(options.chat_template);
        return it != templates.end() ? it->second : options.chat_template;
    }
    if (!options.tools.empty()) {
        if (const auto it = templates.find("tool_use"); it != templates.end()) return it->second;
    }
    if (const auto it = templates.find("default"); it != templates.end()) return it->second;
    std::string names;
    for (const auto & t : templates) add_to_list(names, t.first);
    throw Error(names.empty() ? "the tokenizer has no chat template" : "the tokenizer has no default chat template, but: " + names);
}

// Without what the template puts after the last message.
std::string cut_after(std::string text, const common_json & message) {
    const auto & content = message.at("content");
    std::string  last;
    if (content.is_string()) {
        last = content.get<std::string>();
    } else {
        for (const auto & part : content) {
            if (part.contains("text")) last = part.at("text").get<std::string>();
        }
    }
    last                 = unicode::sanitize(last);
    const auto   trimmed = unicode::strip(last), whole = unicode::strip(last, false);
    const size_t at      = text.rfind(trimmed);
    if (at == std::string::npos) throw Error("the chat template changes the last message, so it cannot be continued");
    text.resize(at + (text.compare(at, whole.size(), whole) == 0 ? whole.size() : trimmed.size()));
    return text;
}

std::string render(const std::string & source, const jinja::program & program, const common_json & variables) {
    jinja::context context(source);
    jinja::global_from_json(context, variables, false);
    jinja::runtime runtime(context);
    return jinja::runtime::gather_string_parts(runtime.execute(program))->as_string().str();
}

common_json as_parts(const std::string & text) {
    common_json part = common_json::object(), parts = common_json::array();
    part["type"] = "text";
    part["text"] = text;
    parts.push_back(part);
    return parts;
}

// Whether the template writes the content of a message of this role.
bool shows(const std::string & source, const jinja::program & program, common_json variables, const std::string & role, bool parts) {
    const std::string marker = "tfcpp-probe";
    common_json       chat   = common_json::array();
    const auto        add    = [&](const std::string & from, const common_json & content) {
        common_json message = common_json::object();
        message["role"]    = from;
        message["content"] = content;
        chat.push_back(message);
    };
    const bool first = role == "system" || role == "developer";
    if (role != "user" && !first) add("user", as_parts("Hi"));
    add(role, parts ? as_parts(marker) : common_json(marker));
    if (first) add("user", as_parts("Hi"));
    variables["messages"] = chat;
    try {
        return render(source, program, variables).find(marker) != std::string::npos;
    } catch (const std::exception &) {
        return false;
    }
}

// Some templates, such as those of LiteRT-LM, only take content that is a list of parts and leave out a text without an error.
bool only_takes_parts(const std::string & source, const jinja::program & program, const common_json & variables) {
    return source.find("type") != std::string::npos && !shows(source, program, variables, "user", false) && shows(source, program, variables, "user", true);
}

} // namespace

std::string render_chat(const Tokenizer::ChatTemplates & templates, const std::string & messages, const ChatOptions & options,
                        const std::map<std::string, std::string> & special_tokens) {
    if (options.add_generation_prompt && options.continue_final_message) throw Error("a chat cannot both continue the last message and begin a new one");
    const std::string & source = choose(templates, options);
    try {
        const auto parse = [](const std::string & s) { return s.empty() ? common_json(nullptr) : common_json::parse(s); };
        const auto chat  = parse(messages);
        if (!chat.is_array()) throw Error("the messages must be a JSON array");

        common_json variables = common_json::object();
        variables["messages"]              = chat;
        variables["tools"]                 = parse(options.tools);
        variables["documents"]             = parse(options.documents);
        variables["add_generation_prompt"] = options.add_generation_prompt;
        for (const auto & [name, token] : special_tokens) variables[name] = token;
        if (!options.variables.empty()) {
            const auto more = parse(options.variables);
            if (!more.is_object()) throw Error("the variables of the chat template must be a JSON object");
            for (auto it = more.begin(); it != more.end(); ++it) variables[it.key()] = it.value();
        }

        jinja::lexer   lexer;
        jinja::program program = jinja::parse_from_tokens(lexer.tokenize(source));
        const auto     is_text = [](const common_json & message) { return message.is_object() && message.contains("content") && message.at("content").is_string(); };
        if (std::any_of(chat.begin(), chat.end(), is_text) && only_takes_parts(source, program, variables)) {
            // Other roles can still need a text, as the assistant does in TranslateGemma.
            std::map<std::string, bool> takes_text{ { "user", false } };
            const auto                  needs_parts = [&](const common_json & message) {
                if (!is_text(message)) return false;
                const std::string role = message.contains("role") && message.at("role").is_string() ? message.at("role").get<std::string>() : "user";
                if (!takes_text.count(role)) takes_text[role] = shows(source, program, variables, role, false);
                return !takes_text[role];
            };
            common_json with_parts = common_json::array();
            for (common_json message : chat) {
                if (needs_parts(message)) message["content"] = as_parts(message.at("content").get<std::string>());
                with_parts.push_back(message);
            }
            variables["messages"] = with_parts;
        }
        std::string text = render(source, program, variables);
        if (options.continue_final_message && chat.size() > 0) text = cut_after(std::move(text), chat.at(chat.size() - 1));
        return text;
    } catch (const Error &) {
        throw;
    } catch (const std::exception & e) {
        throw Error(std::string("cannot apply the chat template: ") + e.what());
    }
}

std::vector<std::string> literals_of(const std::string & chat_template) {
    std::vector<std::string> out;
    for (const auto & token : jinja::lexer().tokenize(chat_template).tokens) {
        if (token.t == jinja::token::text || token.t == jinja::token::string_literal) out.push_back(token.value);
    }
    return out;
}

} // namespace transformers::tokenizer
