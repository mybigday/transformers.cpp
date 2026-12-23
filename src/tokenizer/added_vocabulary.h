#pragma once

#include "utils/unicode.h"
#include "transformers/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace transformers::tokenizer {

// Finds added tokens in text: at each position, the longest one.
class AddedMatcher {
public:
    // `content` is what to look for: the normalized text of a token that is `normalized`.
    void add(int64_t id, AddedToken token, std::string content) {
        if (content.empty()) return;
        token.content = std::move(content);
        auto & list   = by_first_byte_[static_cast<uint8_t>(token.content[0])];
        const auto at = std::upper_bound(list.begin(), list.end(), token.content.size(), [](size_t n, const Entry & e) { return n > e.token.content.size(); });
        list.insert(at, { id, std::move(token) });
    }

    // Calls text(start, end) and token(id, start, end) in order.
    template <typename Text, typename Token> void split(const std::string & s, bool special_as_text, bool all_as_text, Text && text, Token && token) const {
        size_t from = 0;
        for (size_t pos = 0; pos < s.size();) {
            const Entry * found = match(s, pos);
            if (!found) {
                pos += unicode::length(s[pos]);
                continue;
            }
            const AddedToken & t     = found->token;
            size_t             start = pos, end = pos + t.content.size();
            // Text after all, but nothing else is looked for inside of it.
            if (all_as_text || (special_as_text && t.special) || (t.single_word && ((start > 0 && unicode::is_word(unicode::at(s, previous(s, start)))) ||
                                                                     (end < s.size() && unicode::is_word(unicode::at(s, end)))))) {
                pos = end;
                continue;
            }
            if (t.lstrip) {
                while (start > from) {
                    const size_t c = previous(s, start);
                    if (c < from || !unicode::is_whitespace(unicode::at(s, c))) break;
                    start = c;
                }
            }
            if (t.rstrip) {
                while (end < s.size() && unicode::is_whitespace(unicode::at(s, end))) end += unicode::length(s[end]);
            }
            if (start > from) text(from, start);
            token(found->id, start, end);
            from = pos = end;
        }
        if (from < s.size()) text(from, s.size());
    }

private:
    struct Entry {
        int64_t    id;
        AddedToken token;
    };

    static size_t previous(const std::string & s, size_t pos) {
        do --pos;
        while (pos > 0 && unicode::is_continuation(s[pos]));
        return pos;
    }

    const Entry * match(const std::string & s, size_t pos) const {
        for (const Entry & e : by_first_byte_[static_cast<uint8_t>(s[pos])]) {
            if (s.compare(pos, e.token.content.size(), e.token.content) == 0) return &e;
        }
        return nullptr;
    }

    std::vector<Entry> by_first_byte_[256];
};

} // namespace transformers::tokenizer
