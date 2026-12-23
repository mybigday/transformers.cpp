#include "tokenizer/registry.h"

namespace transformers::tokenizer {

// These rules are part of the format: tokenizer.json only turns them on or off, and the original has
// the same list in the same order. Do not add to it.
std::string cleanup(std::string text, bool do_not) {
    static const std::pair<const char *, const char *> rules[] = {
        { " .", "." },     { " ?", "?" },           { " !", "!" },   { " ,", "," },     { " ' ", "'" },    { " n't", "n't" },
        { " 'm", "'m" },   { " do not", " don't" }, { " 's", "'s" }, { " 've", "'ve" }, { " 're", "'re" },
    };
    for (const auto & [from, to] : rules) {
        if (do_not || std::string_view(from) != " do not") text = replace_text(std::move(text), from, to);
    }
    return text;
}

namespace {

Decoder make_word_piece(const json & config) {
    return [prefix = config.value("prefix", "##"), clean = config.value("cleanup", true)](Tokens tokens) {
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i > 0) {
                if (starts_with(tokens[i], prefix)) tokens[i].erase(0, prefix.size());
                else tokens[i].insert(0, 1, ' ');
            }
            if (clean) tokens[i] = cleanup(std::move(tokens[i]));
        }
        return tokens;
    };
}

} // namespace

TFCPP_REGISTER(word_piece_decoder) {
    registry.add_decoder("WordPiece", make_word_piece);
}

} // namespace transformers::tokenizer
