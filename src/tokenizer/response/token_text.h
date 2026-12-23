#pragma once

#include "tokenizer/added_vocabulary.h"
#include "tokenizer/response/content_parsers.h"
#include "transformers/tokenizer.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace transformers::tokenizer {

// The control tokens of a tokenizer (Tokenizer::control_tokens), to look for in text.
class ControlTokens {
public:
    explicit ControlTokens(const Tokenizer & tokenizer);

    const std::string * find(int64_t id) const; // null when it is another token

    // Puts a mark between the characters of each one in the text, so that no delimiter matches it.
    std::string mark(const std::string & text) const;

    // How much of the text is certain: at its end there can be the beginning of one.
    size_t certain(const std::string & text) const;

private:
    std::unordered_map<int64_t, std::string> ids_;
    std::vector<std::string>                 sorted_;
    size_t                                   longest_ = 0;
    AddedMatcher                             matcher_;
};

void  remove_marks(std::string & text);
Json without_marks(const Json & value);

// Turns ids into text in which only those control tokens that are tokens look like it. When a model writes one with other
// tokens, because it writes about it, that is only text.
class TokenText {
public:
    TokenText(const Tokenizer & tokenizer, const ControlTokens & control_tokens) : control_tokens_(&control_tokens), stream_(tokenizer, false) {}

    std::string feed(const std::vector<int64_t> & ids);
    std::string flush() { return mark(stream_.finish(), true); } // all that was held back; what follows is a new text
    std::string release() { return mark({}, true); } // only what could have become a control token

private:
    std::string mark(const std::string & text, bool last);

    const ControlTokens * control_tokens_;
    DecodeStream          stream_;
    std::string           held_;
};

} // namespace transformers::tokenizer
