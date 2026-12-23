#include "tokenizer/response/response_template.h"

#include "transformers/error.h"

#include <algorithm>
#include <initializer_list>

namespace transformers::tokenizer {

namespace {

void check_keys(const std::string & where, const Json & object, std::initializer_list<const char *> known) {
    for (const auto & item : object.items()) {
        if (std::none_of(known.begin(), known.end(), [&](const char * k) { return item.key() == k; })) throw Error(where + ": unknown key '" + item.key() + "'");
    }
}

// The patterns are those of the `regex` module of Python, where \Z is only the very end.
std::string from_python(const std::string & pattern) {
    std::string out = "(?s)";
    for (size_t i = 0; i < pattern.size(); ++i) {
        out += pattern[i];
        if (pattern[i] == '\\' && i + 1 < pattern.size()) out += pattern[++i] == 'Z' ? 'z' : pattern[i];
    }
    return out;
}

std::optional<Delimiter> make_delimiter(const std::string & where, const Json & config, const std::string & key) {
    const auto text = config.find(key), pattern = config.find(key + "_pattern");
    if (text != config.end() && pattern != config.end()) throw Error(where + ": cannot have both '" + key + "' and '" + key + "_pattern'");
    if (pattern != config.end()) {
        if (!pattern->is_string()) throw Error(where + ": '" + key + "_pattern' must be a string");
        return Delimiter{ unicode::Regex(from_python(pattern->get<std::string>())), false };
    }
    if (text == config.end()) return std::nullopt;
    std::vector<std::string> texts;
    for (const auto & t : text->is_array() ? *text : Json::array({ *text })) {
        if (!t.is_string() || t.get_ref<const std::string &>().empty()) throw Error(where + ": '" + key + "' must be a text, or a list of them, and not empty");
        texts.push_back(t.get<std::string>());
    }
    if (texts.empty()) throw Error(where + ": '" + key + "' is an empty list");
    Delimiter out{ unicode::Regex::any_of(texts), true };
    for (const auto & a : texts) {
        for (const auto & b : texts) out.can_extend |= a.size() > b.size() && a.compare(0, b.size(), b) == 0;
    }
    return out;
}

// "{name}" or "{content.args}"
const unicode::Regex & placeholder() {
    static const unicode::Regex regex(R"(\{(?P<path>\w+(?:\.\w+)*)\})");
    return regex;
}

void check_transform(const std::string & where, const Json & transform) {
    if (transform.is_structured()) {
        for (const auto & v : transform) check_transform(where, v);
    } else if (transform.is_string()) {
        const auto & s     = transform.get_ref<const std::string &>();
        const auto   found = unicode::Regex::Matcher(placeholder()).search(s, 0);
        if (found && (found->start > 0 || found->end < s.size())) throw Error(where + ": the transform '" + s + "' has a placeholder and other text; it can only be one of them");
    }
}

Json fill(const Json & transform, const Json & scope) {
    if (transform.is_structured()) {
        Json out = transform;
        for (auto & v : out) v = fill(v, scope);
        return out;
    }
    if (!transform.is_string()) return transform;
    const auto &            s = transform.get_ref<const std::string &>();
    unicode::Regex::Matcher matcher(placeholder());
    if (!matcher.match_at(s, 0)) return transform;
    const std::string path  = *matcher.groups(s).at("path");
    const Json *     value = &scope;
    for (size_t from = 0; from <= path.size();) {
        const size_t      end = std::min(path.find('.', from), path.size());
        const std::string key = path.substr(from, end - from);
        if (!value->is_object() || !value->contains(key)) throw Error("there is no '" + key + "' for {" + path + "}");
        value = &value->at(key);
        from  = end + 1;
    }
    return *value;
}

Field make_field(const std::string & name, const Json & config) {
    const std::string where = "response template: field '" + name + "'";
    if (!config.is_object()) throw Error(where + " must be an object");
    check_keys(where, config, { "open", "open_pattern", "close", "close_pattern", "content", "content_args", "repeats", "join", "optional", "transform", "transform_each" });
    const std::string content = config.value("content", "text");
    const Json       args    = config.value("content_args", Json::object());
    Field             out;
    out.name     = name;
    out.open     = make_delimiter(where, config, "open");
    out.close    = make_delimiter(where, config, "close");
    out.parse    = make_content_parser(content, args);
    out.streamed = content == "text" || content == "int" || content == "float" || content == "bool";
    out.typed    = content == "json" || content == "python-call-list";
    out.by_tag   = args.contains("value_parser_by");
    out.repeats  = config.value("repeats", false);
    out.optional = config.value("optional", true);
    if (const auto it = config.find("join"); it != config.end() && !it->is_null()) {
        out.join = it->get<std::string>();
        if (!out.repeats) throw Error(where + ": 'join' requires 'repeats'");
    }
    out.transform_each = config.value("transform_each", false);
    if (const auto it = config.find("transform"); it != config.end() && !it->is_null()) {
        check_transform(where, *it);
        out.transform = *it;
        return out;
    }
    if (out.transform_each) throw Error(where + ": 'transform_each' requires 'transform'");
    for (const auto * delimiter : { &out.open, &out.close }) {
        if (*delimiter && !(*delimiter)->regex.group_names().empty()) throw Error(where + ": a pattern has a named group, but there is no 'transform' that uses it");
    }
    return out;
}

} // namespace

Json Field::read(const std::string & text, const Json & captures) const {
    Json value = parse(text);
    if (!transform) return value;
    Json scope = captures;
    if (!transform_each) {
        scope["content"] = std::move(value);
        return fill(*transform, scope);
    }
    if (!value.is_array()) throw Error("field '" + name + "' must be a list");
    Json out = Json::array();
    for (const auto & item : value) {
        if (!item.is_object()) throw Error("field '" + name + "' must be a list of objects");
        scope = captures;
        for (const auto & v : item.items()) scope[v.key()] = v.value();
        out.push_back(fill(*transform, scope));
    }
    return out;
}

ParsedTemplate::ParsedTemplate(const Json & config, std::shared_ptr<const Tokenizer> with) : tokenizer(std::move(with)) {
    const std::string where = "response template";
    if (!config.is_object()) throw Error(where + ": it must be an object");
    if (config.value("version", 1) != 1) throw Error(where + ": version " + config.at("version").dump() + " is not supported");
    check_keys(where, config, { "version", "defaults", "fields", "start_anchor", "start_anchor_pattern" });
    defaults = config.value("defaults", Json::object());
    if (!defaults.is_object()) throw Error(where + ": 'defaults' must be an object");
    const auto it = config.find("fields");
    if (it == config.end() || !it->is_object() || it->empty()) throw Error(where + ": 'fields' must be an object with at least one field");
    for (const auto & field : it->items()) {
        fields.push_back(make_field(field.key(), field.value()));
        if (fields.back().open) continue;
        if (rest) throw Error(where + ": only one field can be without 'open', but '" + fields[*rest].name + "' and '" + field.key() + "' are");
        rest = fields.size() - 1;
    }
    start_ = make_delimiter(where, config, "start_anchor");
    if (!start_) throw Error(where + ": it must have 'start_anchor' or 'start_anchor_pattern'");
    if (tokenizer) control_tokens.emplace(*tokenizer);
}

std::string ParsedTemplate::answer_of(const std::string & prompt) const {
    std::vector<unicode::Regex::Match> found;
    unicode::Regex::Matcher(start_->regex).find_all(prompt, found);
    return found.empty() ? prompt : prompt.substr(found.back().end);
}

} // namespace transformers::tokenizer

namespace transformers {

std::shared_ptr<const ResponseTemplate> ResponseTemplate::from_json(const std::string & json, std::shared_ptr<const Tokenizer> tokenizer) {
    try {
        return std::make_shared<tokenizer::ParsedTemplate>(tokenizer::Json::parse(json), std::move(tokenizer));
    } catch (const nlohmann::json::exception & e) {
        throw Error(std::string("invalid response template: ") + e.what());
    }
}

} // namespace transformers
