#include "transformers/response_parser.h"

#include "tokenizer/response/response_template.h"
#include "tokenizer/response/token_text.h"
#include "transformers/error.h"
#include "utils/stop_strings.h"
#include "utils/string.h"

#include <algorithm>
#include <map>
#include <string_view>
#include <tuple>
#include <utility>

namespace transformers {

using tokenizer::Delimiter;
using tokenizer::Field;
using tokenizer::ParsedTemplate;
using tokenizer::Json;
using Events  = std::vector<ResponseEvent>;
using Matcher = unicode::Regex::Matcher;

namespace {

// The types that a JSON schema allows, in its order.
void add_types(const Json & schema, std::vector<std::string> & out) {
    if (!schema.is_object()) return;
    if (const auto it = schema.find("type"); it != schema.end()) {
        for (const auto & type : it->is_array() ? *it : Json::array({ *it })) {
            if (type.is_string()) out.push_back(type.get<std::string>());
        }
    }
    for (const char * key : { "anyOf", "oneOf" }) {
        if (const auto it = schema.find(key); it != schema.end() && it->is_array()) {
            for (const auto & choice : *it) add_types(choice, out);
        }
    }
    if (const auto it = schema.find("nullable"); it != schema.end() && *it == true && std::find(out.begin(), out.end(), "null") == out.end()) out.push_back("null");
}

// The value of a text for the first type that it fits; else the text.
Json cast(const std::string & text, const std::vector<std::string> & types) {
    const std::string s = std::string(unicode::strip(text));
    for (const auto & type : types) {
        if (type == "integer" || type == "number") {
            const auto whole = tokenizer::read_integer(s);
            if (whole) return *whole;
            const auto number = tokenizer::read_float(s);
            if (!number) continue;
            const double x = number->get<double>();
            if (x == static_cast<double>(static_cast<int64_t>(std::clamp(x, -9e18, 9e18))) && (type == "integer" || s.find('.') == std::string::npos)) return static_cast<int64_t>(x);
            if (type == "number") return *number;
        } else if (type == "boolean") {
            const auto lower = lowercase_ascii(s);
            if (lower == "true" || lower == "1") return true;
            if (lower == "false" || lower == "0") return false;
        } else if (type == "null") {
            if (s == "null" || s == "None") return nullptr;
        } else if (type == "object" || type == "array") {
            try {
                Json value = tokenizer::read_json(text);
                if (type == "object" ? value.is_object() : value.is_array()) return value;
            } catch (const Error &) { // it stays a text
            }
        }
    }
    return text;
}

bool is_empty(const Json & v) { return v.is_null() || (v.is_structured() && v.empty()) || (v.is_string() && v.get_ref<const std::string &>().empty()); }

std::string dump(const Json & v) { return v.dump(-1, ' ', false, Json::error_handler_t::replace); }

} // namespace

struct ResponseParser::Impl {
    Impl(std::shared_ptr<const ResponseTemplate> from, const std::string & tools, std::vector<std::string> stop_strings) : stops(std::move(stop_strings)) {
        if (!from) throw Error("there is no response template");
        spec = std::static_pointer_cast<const ParsedTemplate>(std::move(from));
        for (const auto & field : spec->fields) {
            const auto matcher = [](const std::optional<Delimiter> & d) { return d ? std::optional<Matcher>(d->regex) : std::nullopt; };
            open.push_back(matcher(field.open));
            close.push_back(matcher(field.close));
        }
        if (spec->tokenizer) token_text.emplace(*spec->tokenizer, *spec->control_tokens);
        output  = spec->defaults;
        current = spec->rest;
        read_tools(tools);
    }

    void read_tools(const std::string & tools) {
        if (tools.empty()) return;
        const Json list = Json::parse(tools, nullptr, false);
        if (list.is_null()) return;
        if (!list.is_array()) throw Error("the tools must be a JSON array");
        for (const auto & tool : list) {
            if (!tool.is_object()) continue;
            const Json function = tool.value("function", tool);
            if (!function.is_object() || !function.contains("name") || !function.at("name").is_string()) continue;
            auto & types = parameters[function.at("name").get<std::string>()];
            types.clear();
            const auto all = function.find("parameters");
            if (all == function.end() || !all->is_object()) continue;
            const auto properties = all->find("properties");
            if (properties == all->end() || !properties->is_object()) continue;
            for (const auto & p : properties->items()) add_types(p.value(), types[p.key()]);
        }
    }

    // The part of the prompt that belongs to the answer.
    void begin(const std::string & prompt) {
        buffer = spec->answer_of(prompt);
        if (!buffer.empty()) process(initial, false);
    }

    void begin(const std::vector<int64_t> & prompt) {
        if (!spec->tokenizer) throw Error("this response template has no tokenizer, so its parsers read text");
        std::string text = token_text->feed(prompt);
        text += token_text->release();
        auto              next = *token_text;
        const std::string cut  = next.flush(); // a character at the end that is not complete
        begin(text + cut);
        // The text of a token can depend on those before it, such as whether it begins with a space. That is right for a field that
        // goes on, but not for a new one.
        if (!opened || !cut.empty()) token_text = std::move(next);
    }

    template <class F> Events guard(F && f) {
        if (done) throw Error("the answer is over already, or could not be read");
        Events events;
        done = true; // when it throws
        f(events);
        done = false;
        return events;
    }

    void add(const std::string & text, bool last) { buffer += stops.release(text, last); }

    // One pass over what is new: finds delimiters, and gives the text between them to the fields.
    void process(Events & events, bool last) {
        while (true) {
            size_t     hold  = buffer.size();
            const auto found = scan(last, hold);
            if (found) {
                if (found->match.start > pos) take(events, buffer.substr(pos, found->match.start - pos));
                pos = found->match.end;
                if (found->opens) {
                    end_field(events);
                    current  = found->field;
                    opened   = true;
                    captures = found->captures;
                    events.push_back({ ResponseEvent::Type::open, spec->fields[*current].name, {}, false, {} });
                } else {
                    const bool had_content = opened;
                    for (const auto & c : found->captures.items()) captures[c.key()] = c.value();
                    end_field(events);
                    if (!had_content && found->match.start == found->match.end) break; // it would match here again
                }
                continue;
            }
            // Up to where a delimiter may be beginning.
            const size_t end = last ? buffer.size() : hold;
            if (end > pos) {
                take(events, buffer.substr(pos, end - pos));
                pos = end;
            }
            if (last) end_field(events);
            break;
        }
    }

    struct Found {
        unicode::Regex::Match match;
        bool                  opens;
        size_t                field;
        Json                 captures;
    };

    // The first delimiter that is certain, and the longest of those that begin together. `hold`: where one begins that more
    // text could complete or change.
    std::optional<Found> scan(bool last, size_t & hold) {
        std::optional<Found> best;
        const auto           look = [&](size_t i, bool opens) {
            const Field & field     = spec->fields[i];
            const auto &  delimiter = opens ? field.open : field.close;
            if (!delimiter) return;
            Matcher &  matcher = *(opens ? open : close)[i];
            const auto match   = matcher.search(buffer, pos, !last);
            if (!match) return;
            if (!last && (match->partial || can_change(*delimiter, matcher, *match))) {
                hold = std::min(hold, match->start);
                return;
            }
            if (best) {
                const auto rank = [&](const unicode::Regex::Match & m, bool o, size_t f) { return std::make_tuple(m.start, buffer.size() - m.end, !o, std::string_view(spec->fields[f].name)); };
                if (!(rank(*match, opens, i) < rank(best->match, best->opens, best->field))) return;
            }
            Json captures = Json::object();
            for (auto & [name, text] : matcher.groups(buffer)) {
                if (text) captures[name] = std::move(*text);
            }
            best = Found{ *match, opens, i, std::move(captures) };
        };
        if (current && current != spec->rest) {
            look(*current, false);
        } else {
            for (size_t i = 0; i < spec->fields.size(); ++i) look(i, true);
            if (spec->rest) look(*spec->rest, false);
        }
        if (best && best->match.start >= hold) best.reset();
        return best;
    }

    // Whether more text could change a match.
    bool can_change(const Delimiter & delimiter, Matcher & matcher, const unicode::Regex::Match & match) {
        if (match.end == buffer.size()) return match.start == match.end || !delimiter.literal || delimiter.can_extend;
        if (delimiter.literal) return false;
        // It can depend on the end of the text, as with "$". So look what it is with one more character.
        const auto before = matcher.groups(buffer);
        buffer += '\0';
        const auto again   = matcher.match_at(buffer, match.start);
        const bool changed = !again || again->end != match.end || matcher.groups(buffer) != before;
        buffer.pop_back();
        matcher.match_at(buffer, match.start); // for its groups
        return changed;
    }

    void take(Events & events, std::string text) {
        if (!current) return;
        const Field & field = spec->fields[*current];
        if (!opened) {
            events.push_back({ ResponseEvent::Type::open, field.name, {}, false, {} });
            opened = true;
        }
        body += text;
        if (token_text) tokenizer::remove_marks(text);
        events.push_back({ ResponseEvent::Type::chunk, field.name, std::move(text), !field.streamed, {} });
    }

    // Ends the field that is open, if any. After it comes the one that has the rest.
    void end_field(Events & events) {
        if (current && opened) {
            const Field & field = spec->fields[*current];
            Json         value = field.read(body, captures);
            if (token_text) value = tokenizer::without_marks(value);
            if (!parameters.empty() && !field.by_tag) cast_arguments(value, field.typed);
            events.push_back({ ResponseEvent::Type::close, field.name, {}, false, dump(value) });
            auto it = output.find(field.name);
            if (field.join) {
                if (!value.is_string()) throw Error("field '" + field.name + "': 'join' requires texts");
                output[field.name] = it == output.end() ? value.get<std::string>() : it->get<std::string>() + *field.join + value.get<std::string>();
            } else if (field.repeats) {
                if (it == output.end()) output[field.name] = Json::array();
                output[field.name].push_back(std::move(value));
            } else {
                output[field.name] = std::move(value);
            }
        }
        current  = spec->rest;
        opened   = false;
        captures = Json::object();
        body.clear();
    }

    // Gives the arguments of a call, or of a list of them, the types that the tool has.
    void cast_arguments(Json & value, bool typed) const {
        if (value.is_array()) {
            for (auto & item : value) cast_arguments(item, typed);
            return;
        }
        if (!value.is_object() || !value.contains("function")) return;
        Json & function = value["function"];
        if (!function.is_object() || !function.contains("name") || !function["name"].is_string() || !function.contains("arguments") || !function["arguments"].is_object()) return;
        const auto tool = parameters.find(function["name"].get<std::string>());
        if (tool == parameters.end()) return;
        for (const auto & argument : function["arguments"].items()) {
            const auto it = tool->second.find(argument.key());
            if (it == tool->second.end() || it->second.empty()) continue;
            const auto & types = it->second;
            const auto   has   = [&](const char * type) { return std::find(types.begin(), types.end(), type) != types.end(); };
            Json &      v     = argument.value();
            if (typed && has("string")) continue;
            if (v.is_string()) {
                v = cast(v.get<std::string>(), types);
            } else if (v.is_array() && !has("array")) { // the same argument several times
                for (auto & item : v) {
                    if (item.is_string()) item = cast(item.get<std::string>(), types);
                }
            }
        }
    }

    std::string message() const {
        Json out = Json::object();
        for (const auto & v : output.items()) {
            if (spec->defaults.contains(v.key()) || !is_empty(v.value())) out[v.key()] = v.value();
        }
        return dump(out);
    }

    std::shared_ptr<const ParsedTemplate>                                spec;
    std::vector<std::optional<Matcher>>                                  open, close; // of each field
    std::map<std::string, std::map<std::string, std::vector<std::string>>> parameters;  // of each tool: the types of each one
    std::optional<tokenizer::TokenText>                                  token_text;
    StopStrings                                                          stops;
    std::string                                                          partial; // the beginning of a character

    std::string           buffer; // all of the answer
    size_t                pos = 0;
    Json                 output;
    std::optional<size_t> current;
    bool                  opened   = false; // whether there is an event for the current field
    Json                 captures = Json::object();
    std::string           body;
    bool                  done = false;
    Events                initial;
};

ResponseParser::ResponseParser(std::shared_ptr<const ResponseTemplate> response_template, const std::vector<int64_t> & prompt, const std::string & tools, std::vector<std::string> stop_strings)
    : impl_(std::make_unique<Impl>(std::move(response_template), tools, std::move(stop_strings))) {
    impl_->begin(prompt);
}

ResponseParser::ResponseParser(std::shared_ptr<const ResponseTemplate> response_template, const std::string & prompt, const std::string & tools, std::vector<std::string> stop_strings)
    : impl_(std::make_unique<Impl>(std::move(response_template), tools, std::move(stop_strings))) {
    const auto & tokenizer = impl_->spec->tokenizer;
    if (!tokenizer) {
        impl_->begin(unicode::sanitize(prompt));
        return;
    }
    EncodeOptions encode;
    encode.add_special_tokens = false;
    impl_->begin(tokenizer->encode(prompt, std::nullopt, encode).ids);
}

ResponseParser::ResponseParser(ResponseParser &&) noexcept             = default;
ResponseParser & ResponseParser::operator=(ResponseParser &&) noexcept = default;
ResponseParser::~ResponseParser()                                      = default;

const std::vector<ResponseEvent> & ResponseParser::initial_events() const { return impl_->initial; }

std::vector<ResponseEvent> ResponseParser::feed(const std::vector<int64_t> & ids) {
    if (!impl_->token_text) throw Error("this response template has no tokenizer, so its parsers read text");
    return impl_->guard([&](Events & events) {
        impl_->add(impl_->token_text->feed(ids), false);
        impl_->process(events, false);
    });
}

std::vector<ResponseEvent> ResponseParser::feed(const std::string & text) {
    if (impl_->token_text) throw Error("this response template has a tokenizer, so its parsers read token ids");
    return impl_->guard([&](Events & events) {
        // Only whole characters
        std::string all = std::exchange(impl_->partial, {}) + text;
        for (size_t n = 1; n <= std::min<size_t>(all.size(), 3); ++n) {
            const char c = all[all.size() - n];
            if (unicode::is_continuation(c)) continue;
            if (unicode::length(c) > n) {
                impl_->partial = all.substr(all.size() - n);
                all.resize(all.size() - n);
            }
            break;
        }
        impl_->add(unicode::sanitize(all), false);
        impl_->process(events, false);
    });
}

std::vector<ResponseEvent> ResponseParser::finish() {
    auto events = impl_->guard([&](Events & out) {
        impl_->add(impl_->token_text ? impl_->token_text->flush() : unicode::sanitize(impl_->partial), true);
        impl_->process(out, true);
        for (const auto & field : impl_->spec->fields) {
            if (!field.optional && !impl_->output.contains(field.name)) throw Error("the answer has no '" + field.name + "'");
        }
    });
    impl_->done = true;
    return events;
}

std::string ResponseParser::message() const { return impl_->message(); }

namespace {

template <class T> std::string parse(std::shared_ptr<const ResponseTemplate> response_template, const T & answer, const T & prompt, const std::string & tools) {
    ResponseParser parser(std::move(response_template), prompt, tools);
    parser.feed(answer);
    parser.finish();
    return parser.message();
}

} // namespace

std::string parse_response(std::shared_ptr<const ResponseTemplate> response_template, const std::vector<int64_t> & answer, const std::vector<int64_t> & prompt, const std::string & tools) {
    return parse(std::move(response_template), answer, prompt, tools);
}
std::string parse_response(std::shared_ptr<const ResponseTemplate> response_template, const std::string & answer, const std::string & prompt, const std::string & tools) {
    return parse(std::move(response_template), answer, prompt, tools);
}

} // namespace transformers
