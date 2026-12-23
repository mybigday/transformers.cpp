#pragma once

#include "tokenizer/tokenizer_json.h"

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace transformers::tokenizer {

using Tokens = std::vector<std::string>;

// Turns tokens into parts of the text, which are then joined.
struct Decoder {
    Decoder() = default;
    template <typename F, typename = decltype(std::declval<F &>()(Tokens()))>
    Decoder(F decode, std::function<std::optional<std::string>(const std::string &)> bytes = nullptr) : decode(std::move(decode)), bytes(std::move(bytes)) {}

    std::function<Tokens(Tokens)> decode;

    // For tokens that can be a part of a character, which `decode` cannot show: their bytes. Nothing for others.
    std::function<std::optional<std::string>(const std::string & token)> bytes;

    explicit operator bool() const { return decode != nullptr; }
    Tokens   operator()(Tokens tokens) const { return decode(std::move(tokens)); }
};

// What `"cleanup": true` of WordPiece and CTC means. transformers has the same for
// clean_up_tokenization_spaces, but without the rule for "do not". In wordpiece.cpp.
std::string cleanup(std::string text, bool do_not = true);

} // namespace transformers::tokenizer
