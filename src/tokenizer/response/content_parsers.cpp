#include "tokenizer/response/content_parsers.h"

#include "transformers/error.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace transformers::tokenizer {

namespace {

constexpr int kMaxJsonDepth = 500; // writing it is recursive

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// Digits, with a "_" between two of them; adds them to `out`.
bool read_digits(std::string_view s, size_t & at, std::string & out) {
    const size_t begin = at;
    for (; at < s.size(); ++at) {
        if (is_digit(s[at])) {
            out += s[at];
        } else if (!(s[at] == '_' && at > begin && s[at - 1] != '_' && at + 1 < s.size() && is_digit(s[at + 1]))) {
            break;
        }
    }
    return at > begin;
}

std::string without_zeros(const std::string & digits) {
    const size_t at = digits.find_first_not_of('0');
    return at == std::string::npos ? "0" : digits.substr(at);
}

template <class T> T arg(const Json & args, const char * key, T fallback) {
    const auto it = args.find(key);
    if (it == args.end() || it->is_null()) return fallback;
    try {
        return it->get<T>();
    } catch (const Json::exception &) {
        throw Error(std::string("response template: '") + key + "' has a wrong type");
    }
}

std::string quote(const std::string & s) { return Json(s).dump(); }

ContentParser make_text(const Json & args) {
    if (!arg(args, "strip", true)) return [](const std::string & text) { return Json(text); };
    return [](const std::string & text) { return Json(std::string(unicode::strip(text))); };
}

ContentParser make_number(std::optional<Json> (*read)(const std::string &), const char * what) {
    return [=](const std::string & text) {
        if (auto out = read(text)) return *out;
        throw Error(std::string("not ") + what + ": " + quote(text));
    };
}

ContentParser make_json(const Json & args) {
    const auto delims       = arg(args, "string_delims", std::vector<std::pair<std::string, std::string>>());
    const bool bare_keys    = arg(args, "unquoted_keys", false);
    const bool allow_others = arg(args, "allow_non_json", false);
    for (const auto & d : delims) {
        if (d.first.empty() || d.second.empty()) throw Error("response template: a string delimiter is empty");
    }
    return [=](const std::string & text) {
        // Strings in delimiters of the model become \x01<number>\x02 until the rest is JSON.
        if (!delims.empty() && text.find_first_of("\x01\x02") != std::string::npos) throw Error("the JSON has characters \\x01 or \\x02: " + quote(text));
        std::string              work = text;
        std::vector<std::string> strings;
        for (const auto & [open, close] : delims) {
            std::string out;
            size_t      from = 0;
            while (true) {
                const size_t begin = work.find(open, from), end = begin == std::string::npos ? begin : work.find(close, begin + open.size());
                if (end == std::string::npos) break;
                out.append(work, from, begin - from).append("\x01" + std::to_string(strings.size()) + "\x02");
                strings.push_back(work.substr(begin + open.size(), end - begin - open.size()));
                from = end + close.size();
            }
            work = out.append(work, from, std::string::npos);
        }
        if (bare_keys) {
            // The first alternative takes whole strings, in which nothing is a key.
            static const unicode::Regex pattern(R"("(?:\\.|[^"\\])*"|(?<=[{,])\s*(?P<key>\w+)\s*:)");
            unicode::Regex::Matcher     matcher(pattern);
            std::string                 out;
            size_t                      from = 0;
            while (const auto found = matcher.search(work, from)) {
                out.append(work, from, found->start - from);
                const auto key = matcher.groups(work).at("key");
                if (key) {
                    out += quote(*key) + ":";
                } else {
                    out.append(work, found->start, found->end - found->start);
                }
                from = found->end;
            }
            work = out.append(work, from, std::string::npos);
        }
        if (!strings.empty()) {
            std::string out;
            for (size_t at = 0; at < work.size(); ++at) {
                if (work[at] != '\x01') {
                    out += work[at];
                    continue;
                }
                const size_t end = work.find('\x02', at);
                out += quote(strings.at(std::stoul(work.substr(at + 1, end - at - 1))));
                at = end;
            }
            work = std::move(out);
        }
        try {
            return read_json(work);
        } catch (const Error &) {
            if (!allow_others) throw;
            return Json(std::string(unicode::strip(text)));
        }
    };
}

// {"name": "json", "args": {}}; none leaves the text as it is
ContentParser make_value_parser(const Json & config) {
    if (config.is_null()) return [](const std::string & text) { return Json(text); };
    if (!config.is_object()) throw Error("response template: a value parser must be an object");
    return make_content_parser(arg(config, "name", std::string("text")), config.value("args", Json::object()));
}

ContentParser make_xml_inline(const Json & args) {
    const auto pattern = arg(args, "tag_pattern", std::string());
    if (pattern.empty()) throw Error("xml-inline: 'tag_pattern' is missing");
    const unicode::Regex tag("(?s)" + pattern);
    const auto           names = tag.group_names();
    const auto           has   = [&](const std::string & name) { return std::find(names.begin(), names.end(), name) != names.end(); };
    if (!has("key")) throw Error("xml-inline: 'tag_pattern' must have a named group 'key': " + pattern);
    const auto parse = make_value_parser(args.value("value_parser", Json()));
    const bool merge = arg(args, "merge_duplicates", false);

    std::string                          by;
    std::map<std::string, ContentParser> parsers;
    if (const auto it = args.find("value_parser_by"); it != args.end() && !it->is_null()) {
        if (!it->is_object() || !it->contains("group") || !it->at("group").is_string() || !it->contains("parsers") || !it->at("parsers").is_object()) {
            throw Error("xml-inline: 'value_parser_by' must be an object with 'group' (a named group in tag_pattern) and 'parsers'");
        }
        by = it->at("group").get<std::string>();
        if (!has(by)) throw Error("xml-inline: value_parser_by names group '" + by + "', which tag_pattern does not define: " + pattern);
        for (const auto & p : it->at("parsers").items()) parsers[p.key()] = make_value_parser(p.value());
    }
    return [=](const std::string & text) {
        Json                              out = Json::object();
        std::set<std::string>              merged;
        std::vector<unicode::Regex::Match> tags;
        unicode::Regex::Matcher            matcher(tag);
        matcher.find_all(text, tags, true);
        for (const auto & t : tags) {
            matcher.match_at(text, t.start);
            const auto groups = matcher.groups(text);
            const auto key    = groups.at("key");
            if (!key) throw Error("xml-inline: a tag has no key");
            const ContentParser * parser = &parse;
            if (!by.empty() && groups.at(by)) {
                if (const auto it = parsers.find(*groups.at(by)); it != parsers.end()) parser = &it->second;
            }
            const auto group = groups.find("value");
            Json      value = (*parser)(group != groups.end() ? group->second.value_or("") : "");
            if (!merge || !out.contains(*key)) {
                out[*key] = std::move(value);
                continue;
            }
            if (merged.insert(*key).second) out[*key] = Json::array({ out[*key] });
            out[*key].push_back(std::move(value));
        }
        return out;
    };
}

ContentParser make_kv_lines(const Json & args) {
    const auto line_sep = arg(args, "line_sep", std::string("\n")), kv_sep = arg(args, "kv_sep", std::string(":"));
    const bool strip = arg(args, "strip", true);
    const auto parse = make_value_parser(args.value("value_parser", Json()));
    if (line_sep.empty() || kv_sep.empty()) throw Error("kv-lines: a separator is empty");
    return [=](const std::string & text) {
        const auto clean = [&](std::string_view s) { return std::string(strip ? unicode::strip(s) : s); };
        Json      out   = Json::object();
        for (size_t from = 0; from <= text.size();) {
            const size_t      end  = std::min(text.find(line_sep, from), text.size());
            const std::string line = clean(std::string_view(text).substr(from, end - from));
            from                   = end + line_sep.size();
            const size_t sep       = line.find(kv_sep);
            if (sep != std::string::npos) out[clean(std::string_view(line).substr(0, sep))] = parse(clean(std::string_view(line).substr(sep + kv_sep.size())));
        }
        return out;
    };
}

// [get_weather(city="Paris", days=2)]; strict, by the grammar in the documentation of transformers.
class PythonCallList {
public:
    explicit PythonCallList(const std::string & text) : text_(text) {}

    Json parse() {
        expect('[');
        Json calls = Json::array();
        items(']', [&] {
            std::string function = name("a function name");
            expect('(');
            Json arguments = Json::object();
            items(')', [&] {
                std::string key = name("a keyword argument (positional arguments and trailing commas are not supported)");
                if (!at('=')) fail("expected '=' (positional arguments are not supported)");
                ++pos_;
                add(arguments, std::move(key), value(0));
            });
            calls.push_back({ { "name", std::move(function) }, { "arguments", std::move(arguments) } });
        });
        skip_spaces();
        if (pos_ != text_.size()) fail("unexpected content after the closing ']'");
        return calls;
    }

private:
    [[noreturn]] void fail(const std::string & message) const { throw Error("python-call-list: " + message + " at position " + std::to_string(pos_) + " of " + quote(text_)); }

    char peek(size_t at) const { return at < text_.size() ? text_[at] : '\0'; }
    void skip_spaces() { pos_ = std::min(text_.find_first_not_of(" \t\n\r", pos_), text_.size()); }
    bool at(char c) {
        skip_spaces();
        return pos_ < text_.size() && text_[pos_] == c;
    }
    void expect(char c) {
        if (!at(c)) fail(std::string("expected '") + c + "'");
        ++pos_;
    }

    template <class Item> void items(char close, Item && item) {
        for (bool first = true;; first = false) {
            if (at(close)) {
                ++pos_;
                return;
            }
            if (!first) expect(',');
            item();
        }
    }

    void add(Json & object, std::string key, Json value) const {
        if (object.contains(key)) fail("repeated name '" + key + "'");
        object[std::move(key)] = std::move(value);
    }

    static bool is_name(char c) { return is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

    std::string read_name() {
        size_t end = pos_;
        if (is_name(peek(end)) && !is_digit(peek(end))) {
            while (is_name(peek(end)) || ((peek(end) == '-' || peek(end) == '.') && is_name(peek(end + 1)))) ++end;
        }
        std::string out = text_.substr(pos_, end - pos_);
        pos_            = end;
        return out;
    }

    std::string name(const std::string & what) {
        skip_spaces();
        std::string out = read_name();
        if (out.empty()) fail("expected " + what);
        return out;
    }

    // Four hexadecimal digits after "\u"
    std::optional<char32_t> code_unit(size_t at) const {
        if (peek(at) != '\\' || peek(at + 1) != 'u') return std::nullopt;
        char32_t out = 0;
        for (size_t i = at + 2; i < at + 6; ++i) {
            const char c = peek(i);
            const int  d = is_digit(c) ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (d < 0) return std::nullopt;
            out = out << 4 | static_cast<char32_t>(d);
        }
        return out;
    }

    std::string string() {
        const char  quote = text_[pos_];
        std::string out;
        size_t      at = pos_ + 1;
        while (peek(at) != quote || at >= text_.size()) {
            if (at >= text_.size() || text_[at] == '\n' || text_[at] == '\r') fail("invalid string");
            if (text_[at] != '\\') {
                out += text_[at++];
                continue;
            }
            static const std::string kFrom = "\\'\"/bfnrt", kTo = "\\'\"/\b\f\n\r\t";
            if (const size_t escape = kFrom.find(peek(at + 1)); escape != std::string::npos) {
                out += kTo[escape];
                at += 2;
                continue;
            }
            auto code = code_unit(at);
            if (!code) fail("unsupported escape in the string starting");
            at += 6;
            if (*code >= 0xd800 && *code < 0xdc00) {
                const auto low = code_unit(at);
                if (low && *low >= 0xdc00 && *low < 0xe000) {
                    code = 0x10000 + ((*code - 0xd800) << 10) + (*low - 0xdc00);
                    at += 6;
                }
            }
            if (*code >= 0xd800 && *code < 0xe000) fail("lone surrogate escape in the string starting");
            unicode::append(out, *code);
        }
        pos_ = at + 1;
        return out;
    }

    Json number() {
        size_t     end    = pos_ + (peek(pos_) == '-');
        const auto digits = [&] {
            const size_t begin = end;
            while (is_digit(peek(end))) ++end;
            return end > begin;
        };
        if (peek(end) == '0') {
            ++end;
        } else if (!digits()) {
            return Json();
        }
        bool         integer = true;
        const size_t whole   = end;
        if (peek(end) == '.' && is_digit(peek(end + 1))) {
            ++end;
            digits();
            integer = false;
        }
        if (peek(end) == 'e' || peek(end) == 'E') {
            const size_t before = end++;
            if (peek(end) == '+' || peek(end) == '-') ++end;
            if (digits()) {
                integer = false;
            } else {
                end = before;
            }
        }
        const std::string found = text_.substr(pos_, end - pos_);
        if (integer) {
            const int64_t out = whole - pos_ > 17 ? INT64_MAX : std::stoll(found);
            if (out > kMaxInteger || out < -kMaxInteger) fail("integer outside the range of -(2^53 - 1) to 2^53 - 1");
            pos_ = end;
            return out;
        }
        const auto out = read_float(found);
        if (!out) fail("number too large");
        pos_ = end;
        return *out;
    }

    Json value(int depth) { // `depth`: how many lists and dicts are around it
        if (at('\'') || at('"')) return string();
        if (at('[') || at('{')) {
            if (depth >= kMaxDepth) fail("lists and dicts nested more than " + std::to_string(kMaxDepth) + " levels deep");
            if (text_[pos_++] == '[') {
                Json out = Json::array();
                items(']', [&] { out.push_back(value(depth + 1)); });
                return out;
            }
            Json out = Json::object();
            items('}', [&] {
                if (!at('\'') && !at('"')) fail("dict keys must be strings");
                std::string key = string();
                expect(':');
                add(out, std::move(key), value(depth + 1));
            });
            return out;
        }
        if (Json n = number(); !n.is_null()) return n;
        const size_t      begin = pos_;
        const std::string word  = read_name();
        if (word == "True" || word == "true") return true;
        if (word == "False" || word == "false") return false;
        if (word == "None" || word == "null") return nullptr;
        pos_ = begin;
        fail("expected a string, number, list, dict, True, False or None");
    }

    static constexpr int64_t kMaxInteger = (int64_t(1) << 53) - 1;
    static constexpr int     kMaxDepth   = 100;

    const std::string & text_;
    size_t              pos_ = 0;
};

} // namespace

std::optional<Json> read_integer(const std::string & text) {
    const std::string_view s  = unicode::strip(text);
    size_t                 at = !s.empty() && (s[0] == '-' || s[0] == '+');
    std::string            digits;
    if (!read_digits(s, at, digits) || at != s.size()) return std::nullopt;
    digits = without_zeros(digits);
    return Json::parse((s[0] == '-' && digits != "0" ? "-" : "") + digits); // beyond 64 bits it becomes a double
}

// Through the JSON parser, because functions of the standard library depend on the locale or are not everywhere.
std::optional<Json> read_float(const std::string & text) {
    const std::string_view s  = unicode::strip(text);
    size_t                 at = !s.empty() && (s[0] == '-' || s[0] == '+');
    std::string            whole, fraction, exponent;
    const bool             has_whole    = read_digits(s, at, whole);
    bool                   has_fraction = false;
    if (at < s.size() && s[at] == '.') {
        ++at;
        has_fraction = read_digits(s, at, fraction);
    }
    if (!has_whole && !has_fraction) return std::nullopt;
    if (at < s.size() && (s[at] == 'e' || s[at] == 'E')) {
        ++at;
        exponent = "e";
        if (at < s.size() && (s[at] == '-' || s[at] == '+')) exponent += s[at++];
        if (!read_digits(s, at, exponent)) return std::nullopt;
    }
    if (at != s.size()) return std::nullopt;
    const Json out = Json::parse((s[0] == '-' ? "-" : "") + without_zeros(whole) + "." + (fraction.empty() ? "0" : fraction) + exponent, nullptr, false);
    return out.is_discarded() || !std::isfinite(out.get<double>()) ? std::nullopt : std::optional<Json>(out.get<double>());
}

Json read_json(const std::string & text) {
    try {
        return Json::parse(text, [](int depth, Json::parse_event_t, Json &) {
            if (depth > kMaxJsonDepth) throw Error("the JSON is nested too deeply");
            return true;
        });
    } catch (const Json::exception & e) {
        throw Error(std::string("not JSON: ") + e.what() + ": " + quote(text));
    }
}

ContentParser make_content_parser(const std::string & name, const Json & args) {
    if (!args.is_object()) throw Error("response template: the arguments of '" + name + "' must be an object");
    if (name == "text") return make_text(args);
    if (name == "int") return make_number(read_integer, "an integer");
    if (name == "float") return make_number(read_float, "a number");
    if (name == "bool") {
        return [](const std::string & text) {
            const auto s = lowercase_ascii(std::string(unicode::strip(text)));
            return Json(s == "true" || s == "1");
        };
    }
    if (name == "json") return make_json(args);
    if (name == "xml-inline") return make_xml_inline(args);
    if (name == "kv-lines") return make_kv_lines(args);
    if (name == "python-call-list") return [](const std::string & text) { return PythonCallList(text).parse(); };
    throw Error("response template: unknown content parser '" + name + "'");
}

} // namespace transformers::tokenizer
