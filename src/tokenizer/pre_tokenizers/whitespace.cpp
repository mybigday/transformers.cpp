#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

// Words, and runs of what is neither a word nor a space.
PreTokenizer make_whitespace(const json &) {
    return [](Pieces & pieces) {
        split_pieces(pieces, [](std::string_view s, std::vector<Range> & matches) {
            enum Kind { space, word, other };
            matches.clear();
            Kind previous = space;
            for (size_t at = 0, n = 0; at < s.size(); at += n) {
                n                = unicode::length(s[at]);
                const char32_t c = unicode::at(s, at);
                const Kind  kind = unicode::is_word(c) ? word : unicode::is_whitespace(c) ? space : other;
                if (kind != space) {
                    if (kind == previous) matches.back().end = at + n;
                    else matches.push_back({ at, at + n });
                }
                previous = kind;
            }
        }, true, Behavior::removed);
    };
}

PreTokenizer make_whitespace_split(const json &) {
    return [](Pieces & pieces) { split_characters(pieces, unicode::is_whitespace, Behavior::removed); };
}

} // namespace

TFCPP_REGISTER(whitespace) {
    registry.add_pre_tokenizer("Whitespace", make_whitespace);
    registry.add_pre_tokenizer("WhitespaceSplit", make_whitespace_split);
}

} // namespace transformers::tokenizer
