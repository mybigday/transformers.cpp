#include "utils/unicode.h"

#include "transformers/error.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <utf8proc.h>

#include <algorithm>

namespace transformers::unicode {

namespace {

utf8proc_category_t category(char32_t c) {
    return utf8proc_category(static_cast<utf8proc_int32_t>(c));
}

// Each table has the first character of a range, the first one after it, and so on.
#include "utils/unicode_tables.inc"

template <size_t n> bool contains(const uint32_t (&table)[n], char32_t c) {
    return (std::upper_bound(table, table + n, static_cast<uint32_t>(c)) - table) % 2 == 1;
}

// The length of the invalid bytes at `pos`: a character that is cut short is one piece, as the Unicode
// standard recommends and as Python and Rust do.
size_t invalid_length(std::string_view s, size_t pos) {
    const auto byte = [&](size_t i) { return pos + i < s.size() ? static_cast<uint8_t>(s[pos + i]) : 0; };
    const auto lead = byte(0), second = byte(1);
    if (lead < 0xc2 || lead > 0xf4) return 1;
    const uint8_t low  = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
    const uint8_t high = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
    if (second < low || second > high) return 1;
    return lead >= 0xf0 && (byte(2) & 0xc0) == 0x80 ? 3 : 2;
}

} // namespace

void for_each(std::string_view s, const std::function<void(char32_t, size_t, size_t)> & f) {
    for (size_t pos = 0; pos < s.size();) {
        utf8proc_int32_t c    = 0;
        utf8proc_ssize_t used = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(s.data()) + pos,
                                                 static_cast<utf8proc_ssize_t>(s.size() - pos), &c);
        if (used <= 0) {
            c    = 0xfffd;
            used = static_cast<utf8proc_ssize_t>(invalid_length(s, pos));
        }
        f(static_cast<char32_t>(c), pos, pos + static_cast<size_t>(used));
        pos += static_cast<size_t>(used);
    }
}

Text decode(std::string_view s) {
    Text out;
    out.reserve(s.size());
    for_each(s, [&](char32_t c, size_t, size_t) { out.push_back(c); });
    return out;
}

bool is_valid(std::string_view s) {
    for (size_t pos = 0; pos < s.size();) {
        if (static_cast<uint8_t>(s[pos]) < 0x80) {
            ++pos;
            continue;
        }
        utf8proc_int32_t c    = 0;
        const auto       used = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(s.data()) + pos,
                                                 static_cast<utf8proc_ssize_t>(s.size() - pos), &c);
        if (used <= 0) return false;
        pos += static_cast<size_t>(used);
    }
    return true;
}

std::string sanitize(std::string_view s) {
    if (is_valid(s)) return std::string(s);
    std::string out;
    for_each(s, [&](char32_t c, size_t, size_t) { append(out, c); });
    return out;
}

void append(std::string & out, char32_t c) {
    char bytes[4];
    out.append(bytes, write(bytes, c));
}

bool is_whitespace(char32_t c) {
    if (c == ' ' || (c >= 9 && c <= 13) || c == 0x85) return true;
    const auto k = category(c);
    return k == UTF8PROC_CATEGORY_ZS || k == UTF8PROC_CATEGORY_ZL || k == UTF8PROC_CATEGORY_ZP;
}

bool is_punctuation(char32_t c) {
    return contains(kPunctuation, c);
}

bool is_bert_punctuation(char32_t c) {
    if (c < 0x80) return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    return is_punctuation(c);
}

bool is_number(char32_t c) {
    const auto k = category(c);
    return k >= UTF8PROC_CATEGORY_ND && k <= UTF8PROC_CATEGORY_NO;
}

bool is_mark(char32_t c) {
    return c >= 0x300 && contains(kMarks, c);
}

bool is_nonspacing_mark(char32_t c) {
    return c >= 0x300 && contains(kNonspacingMarks, c);
}

bool is_control(char32_t c) {
    return contains(kControl, c);
}

bool is_word(char32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    static const Regex        word{ std::string(kWord) };
    std::string               s;
    std::vector<Regex::Match> matches;
    append(s, c);
    Regex::Matcher(word).find_all(s, matches);
    return !matches.empty();
}

char32_t lowercase(char32_t c) {
    if (c < 0x80) return c >= 'A' && c <= 'Z' ? c + 32 : c;
    return static_cast<char32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(c)));
}

int combining_class(char32_t c) {
    const int found = utf8proc_get_property(static_cast<utf8proc_int32_t>(c))->combining_class;
    return found == 0 || contains(kUnnormalized, c) ? 0 : found;
}

void decompose(char32_t c, bool compatible, Text & out) {
    if (contains(kUnnormalized, c)) return out.push_back(c);
    utf8proc_int32_t parts[32]; // the longest is 18
    int              last    = 0;
    const auto       options = static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE | (compatible ? UTF8PROC_COMPAT : 0));
    const auto       n       = utf8proc_decompose_char(static_cast<utf8proc_int32_t>(c), parts, 32, options, &last);
    if (n < 0 || n > 32) throw Error("cannot normalize text");
    for (utf8proc_ssize_t i = 0; i < n; ++i) out.push_back(static_cast<char32_t>(parts[i]));
}

std::optional<char32_t> compose(char32_t a, char32_t b) {
    utf8proc_int32_t pair[2] = { static_cast<utf8proc_int32_t>(a), static_cast<utf8proc_int32_t>(b) };
    if (utf8proc_normalize_utf32(pair, 2, static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE)) != 1 || contains(kUnnormalized, static_cast<char32_t>(pair[0]))) return std::nullopt;
    return static_cast<char32_t>(pair[0]);
}

std::vector<std::string_view> graphemes(std::string_view s) {
    std::vector<std::string_view> out;
    utf8proc_int32_t              state = 0, previous = -1;
    size_t                        start = 0;
    for (size_t pos = 0; pos < s.size();) {
        utf8proc_int32_t c    = 0;
        const auto       used = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(s.data()) + pos,
                                                 static_cast<utf8proc_ssize_t>(s.size() - pos), &c);
        if (used <= 0) throw Error("invalid UTF-8");
        if (previous >= 0 && utf8proc_grapheme_break_stateful(previous, c, &state)) {
            out.push_back(s.substr(start, pos - start));
            start = pos;
        }
        previous = c;
        pos += static_cast<size_t>(used);
    }
    if (start < s.size()) out.push_back(s.substr(start));
    return out;
}

Regex::Regex(const std::string & pattern, uint32_t options) {
    int        error = 0;
    PCRE2_SIZE at    = 0;
    auto *     code  = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(), PCRE2_UTF | options, &error, &at, nullptr);
    if (!code) {
        PCRE2_UCHAR message[256] = {};
        pcre2_get_error_message(error, message, sizeof message);
        throw Error("cannot compile regular expression '" + pattern + "': " + reinterpret_cast<const char *>(message));
    }
    code_ = std::shared_ptr<void>(code, [](void * p) { pcre2_code_free(static_cast<pcre2_code *>(p)); });
}

namespace {

// \u0041 of Oniguruma is \x{0041} here
std::string with_known_escapes(const std::string & pattern) {
    std::string out;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const auto is_hex = [](unsigned char c) { return std::isxdigit(c) != 0; };
        if (pattern[i] != '\\' || i + 1 == pattern.size()) {
            out += pattern[i];
        } else if (pattern[i + 1] == 'u' && i + 6 <= pattern.size() && std::all_of(pattern.begin() + static_cast<std::ptrdiff_t>(i + 2), pattern.begin() + static_cast<std::ptrdiff_t>(i + 6), is_hex)) {
            out.append("\\x{").append(pattern, i + 2, 4) += '}';
            i += 5;
        } else {
            out.append(pattern, i++, 2);
        }
    }
    return out;
}

} // namespace

// Oniguruma, which the reference implementation has, knows intersections such as [\p{P}&&[^.]]. Without that option they would
// quietly mean something else.
Regex::Regex(const std::string & pattern) : Regex(with_known_escapes(pattern), PCRE2_UCP | (pattern.find("&&") != std::string::npos ? PCRE2_ALT_EXTENDED_CLASS : 0)) {}

Regex Regex::literal(const std::string & text) {
    return Regex(text, PCRE2_LITERAL);
}

Regex Regex::any_of(std::vector<std::string> texts) {
    std::stable_sort(texts.begin(), texts.end(), [](const std::string & a, const std::string & b) { return a.size() > b.size(); });
    std::string pattern;
    for (const auto & text : texts) {
        if (!pattern.empty()) pattern += '|';
        for (const char c : text) {
            const auto b = static_cast<unsigned char>(c);
            if (b < 0x80 && !std::isalnum(b)) pattern += b < 0x20 ? "\\x" : "\\"; // a control character has no other escape
            if (b < 0x20) {
                pattern += "0123456789abcdef"[b >> 4];
                pattern += "0123456789abcdef"[b & 15];
            } else {
                pattern += c;
            }
        }
    }
    return Regex(pattern, 0);
}

namespace {

template <class F> void each_group(const pcre2_code * code, F && f) {
    uint32_t   count = 0, size = 0;
    PCRE2_SPTR table = nullptr;
    pcre2_pattern_info(code, PCRE2_INFO_NAMECOUNT, &count);
    pcre2_pattern_info(code, PCRE2_INFO_NAMEENTRYSIZE, &size);
    pcre2_pattern_info(code, PCRE2_INFO_NAMETABLE, &table);
    for (uint32_t i = 0; i < count; ++i, table += size) f(std::string(reinterpret_cast<const char *>(table + 2)), static_cast<size_t>(table[0] << 8 | table[1]));
}

} // namespace

std::vector<std::string> Regex::group_names() const {
    std::vector<std::string> out;
    each_group(static_cast<const pcre2_code *>(code_.get()), [&](std::string name, size_t) { out.push_back(std::move(name)); });
    return out;
}

Regex::Matcher::Matcher(const Regex & regex) : code_(regex.code_) {
    data_ = std::shared_ptr<void>(pcre2_match_data_create_from_pattern(static_cast<const pcre2_code *>(code_.get()), nullptr),
                                  [](void * p) { pcre2_match_data_free(static_cast<pcre2_match_data *>(p)); });
    if (!data_) throw Error("out of memory");
}

void Regex::Matcher::find_all(std::string_view s, std::vector<Match> & out, bool empty) {
    out.clear();
    const auto * code = static_cast<const pcre2_code *>(code_.get());
    auto *       data = static_cast<pcre2_match_data *>(data_.get());
    for (size_t pos = 0; pos < s.size() || (empty && pos == s.size());) {
        const int rc = pcre2_match(code, reinterpret_cast<PCRE2_SPTR>(s.data()), s.size(), pos, PCRE2_NO_UTF_CHECK, data, nullptr);
        if (rc == PCRE2_ERROR_NOMATCH) break;
        if (rc < 0) throw Error("regular expression failed with error " + std::to_string(rc));
        const PCRE2_SIZE * range = pcre2_get_ovector_pointer(data);
        if (range[1] > range[0]) {
            out.push_back({ range[0], range[1] });
            pos = range[1];
        } else {
            // Not right after another match, as in Rust
            if (empty && (out.empty() || out.back().end < range[1] || out.back().start == out.back().end)) out.push_back({ range[0], range[1] });
            pos = range[1] < s.size() ? range[1] + length(s[range[1]]) : s.size() + 1;
        }
    }
}

std::optional<Regex::Matcher::Found> Regex::Matcher::run(std::string_view s, size_t from, uint32_t options) {
    auto *    data = static_cast<pcre2_match_data *>(data_.get());
    const int rc   = pcre2_match(static_cast<const pcre2_code *>(code_.get()), reinterpret_cast<PCRE2_SPTR>(s.data()), s.size(), from, PCRE2_NO_UTF_CHECK | options, data, nullptr);
    if (rc == PCRE2_ERROR_NOMATCH) return std::nullopt;
    if (rc < 0 && rc != PCRE2_ERROR_PARTIAL) throw Error("regular expression failed with error " + std::to_string(rc));
    const PCRE2_SIZE * range = pcre2_get_ovector_pointer(data);
    return Found{ { range[0], range[1] }, rc == PCRE2_ERROR_PARTIAL };
}

std::optional<Regex::Matcher::Found> Regex::Matcher::search(std::string_view s, size_t from, bool partial) { return run(s, from, partial ? PCRE2_PARTIAL_SOFT : 0); }
std::optional<Regex::Matcher::Found> Regex::Matcher::match_at(std::string_view s, size_t at) { return run(s, at, PCRE2_ANCHORED); }

std::map<std::string, std::optional<std::string>> Regex::Matcher::groups(std::string_view s) const {
    const PCRE2_SIZE *                                range = pcre2_get_ovector_pointer(static_cast<pcre2_match_data *>(data_.get()));
    std::map<std::string, std::optional<std::string>> out;
    each_group(static_cast<const pcre2_code *>(code_.get()), [&](const std::string & name, size_t i) {
        out[name] = range[2 * i] == PCRE2_UNSET ? std::nullopt : std::optional<std::string>(s.substr(range[2 * i], range[2 * i + 1] - range[2 * i]));
    });
    return out;
}

std::string_view strip(std::string_view s, bool right) {
    size_t start = 0, end = s.size();
    while (start < end && is_whitespace(at(s, start))) start += length(s[start]);
    while (right && end > start) {
        size_t last = end - 1;
        while (is_continuation(s[last])) --last;
        if (!is_whitespace(at(s, last))) break;
        end = last;
    }
    return s.substr(start, end - start);
}

} // namespace transformers::unicode
