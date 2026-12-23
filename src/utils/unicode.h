#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace transformers::unicode {

using Text = std::u32string;

// Invalid bytes become U+FFFD.
Text        decode(std::string_view utf8);
bool        is_valid(std::string_view utf8);
std::string sanitize(std::string_view utf8); // valid UTF-8 comes out as it is
void        append(std::string & out, char32_t c);

// Calls f(c, start, end) for each character; invalid bytes are U+FFFD.
void for_each(std::string_view utf8, const std::function<void(char32_t c, size_t start, size_t end)> & f);

// Length of the character that starts at a lead byte of valid UTF-8.
inline size_t length(char lead) {
    const auto b = static_cast<uint8_t>(lead);
    return b < 0x80 ? 1 : b < 0xe0 ? 2 : b < 0xf0 ? 3 : 4;
}

inline bool is_continuation(char byte) { return (static_cast<uint8_t>(byte) & 0xc0) == 0x80; }

// Writes a character and returns its length.
inline size_t write(char * to, char32_t c) {
    const auto put = [&](size_t i, char32_t bits) { to[i] = static_cast<char>(bits); };
    if (c < 0x80) return put(0, c), 1;
    if (c < 0x800) return put(0, 0xc0 | c >> 6), put(1, 0x80 | (c & 0x3f)), 2;
    if (c < 0x10000) return put(0, 0xe0 | c >> 12), put(1, 0x80 | (c >> 6 & 0x3f)), put(2, 0x80 | (c & 0x3f)), 3;
    return put(0, 0xf0 | c >> 18), put(1, 0x80 | (c >> 12 & 0x3f)), put(2, 0x80 | (c >> 6 & 0x3f)), put(3, 0x80 | (c & 0x3f)), 4;
}

// The character at `pos` of valid UTF-8.
inline char32_t at(std::string_view s, size_t pos) {
    const auto b = [&](size_t i) { return static_cast<char32_t>(static_cast<uint8_t>(s[pos + i])); };
    const auto c = b(0);
    if (c < 0x80) return c;
    if (c < 0xe0) return (c & 0x1f) << 6 | (b(1) & 0x3f);
    if (c < 0xf0) return (c & 0x0f) << 12 | (b(1) & 0x3f) << 6 | (b(2) & 0x3f);
    return (c & 0x07) << 18 | (b(1) & 0x3f) << 12 | (b(2) & 0x3f) << 6 | (b(3) & 0x3f);
}

inline bool is_ascii(std::string_view s) {
    unsigned char any = 0;
    for (const char c : s) any |= static_cast<unsigned char>(c);
    return any < 0x80;
}

// The classes are those of Hugging Face `tokenizers`; see tools/unicode_tables.py.
bool is_whitespace(char32_t c);
bool is_punctuation(char32_t c); // P*
bool is_bert_punctuation(char32_t c); // P* and all symbols of ASCII, each of which BERT makes a token
bool is_number(char32_t c);      // N*
bool is_mark(char32_t c);        // M*
bool is_nonspacing_mark(char32_t c);
bool is_control(char32_t c); // C* except unassigned
bool is_word(char32_t c);    // kWord

// Chinese characters, also those of Japanese and Korean, and 〇
constexpr bool is_han(char32_t c) { return (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x20000 && c <= 0x323af) || c == 0x3007; }

// \w as the reference implementation defines it, which is not that of PCRE.
constexpr char kWord[] = R"([\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\x{200c}\x{200d}])";

char32_t lowercase(char32_t c); // U+0130 is the only one that becomes two, "i" and U+0307

// For normalization forms.
int                     combining_class(char32_t c);
void                    decompose(char32_t c, bool compatible, Text & out); // appends
std::optional<char32_t> compose(char32_t a, char32_t b);

// Without the spaces at the beginning, and at the end. For valid UTF-8.
std::string_view strip(std::string_view utf8, bool right = true);

// The grapheme clusters of valid UTF-8.
std::vector<std::string_view> graphemes(std::string_view utf8);

// A regular expression with Unicode classes.
class Regex {
public:
    struct Match {
        size_t start;
        size_t end;
    };

    explicit Regex(const std::string & pattern);
    static Regex literal(const std::string & text);
    static Regex any_of(std::vector<std::string> texts); // the longest one that fits; there must be one

    std::vector<std::string> group_names() const;

    // Finds all matches. Making one takes longer than most searches, so use it for many.
    class Matcher {
    public:
        explicit Matcher(const Regex & regex);
        void find_all(std::string_view utf8, std::vector<Match> & out, bool empty = false); // clears `out`; `empty`: also matches of no character

        // The first match from `from` on; lookbehinds see what is before. With `partial`, when there is none: where the text
        // ends in what could become one.
        struct Found : Match {
            bool partial;
        };
        std::optional<Found> search(std::string_view utf8, size_t from, bool partial = false);
        std::optional<Found> match_at(std::string_view utf8, size_t at); // only one that begins there

        // The named groups of the last match that was found. Those that took no part have no value.
        std::map<std::string, std::optional<std::string>> groups(std::string_view utf8) const;

    private:
        std::optional<Found> run(std::string_view utf8, size_t from, uint32_t options);

        std::shared_ptr<void> code_, data_;
    };

private:
    Regex(const std::string & pattern, uint32_t options);
    std::shared_ptr<void> code_;
};

} // namespace transformers::unicode
