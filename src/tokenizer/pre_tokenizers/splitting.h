#pragma once

#include "tokenizer/pre_tokenizers/pre_tokenizer.h"

// What the pre-tokenizers that split have in common.
namespace transformers::tokenizer {

enum class Behavior { removed, isolated, merged_with_previous, merged_with_next, contiguous };
Behavior make_behavior(const std::string & name);

// Splits [piece] at the matches, which are relative to it; `invert` splits at what is between them
// instead. Appends to `out`.
void split_at(const Range & piece, const std::vector<Range> & matches, bool invert, Behavior behavior, std::vector<Range> & out);

// Splits each piece. `find` clears a list and puts the matches in a text in it.
template <class Find> void split_pieces(Pieces & pieces, Find && find, bool invert, Behavior behavior) {
    std::vector<Range> matches, out;
    out.reserve(pieces.ranges.size());
    for (const Range & piece : pieces.ranges) {
        find(pieces[piece], matches);
        split_at(piece, matches, invert, behavior, out);
    }
    pieces.ranges = std::move(out);
}

template <class Match> void split_characters(Pieces & pieces, Match && match, Behavior behavior) {
    split_pieces(pieces, [&](std::string_view s, std::vector<Range> & matches) {
        matches.clear();
        for (size_t at = 0, n = 0; at < s.size(); at += n) {
            n = unicode::length(s[at]);
            if (match(unicode::at(s, at))) matches.push_back({ at, at + n });
        }
    }, false, behavior);
}

inline void split_regex(Pieces & pieces, const unicode::Regex & regex, bool invert, Behavior behavior) {
    unicode::Regex::Matcher matcher(regex);
    const bool              empty = behavior == Behavior::isolated || behavior == Behavior::removed; // a match of nothing also splits
    split_pieces(pieces, [&](std::string_view s, std::vector<Range> & matches) { matcher.find_all(s, matches, empty); }, invert, behavior);
}

bool is_bert_punctuation(char32_t c); // punctuation.cpp

} // namespace transformers::tokenizer
