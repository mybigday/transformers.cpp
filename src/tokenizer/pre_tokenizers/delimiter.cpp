#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_delimiter(const json & config) {
    const char32_t delimiter = unicode::decode(config.at("delimiter").get<std::string>()).at(0);
    return [=](Pieces & pieces) { split_characters(pieces, [=](char32_t c) { return c == delimiter; }, Behavior::removed); };
}

} // namespace

TFCPP_REGISTER(char_delimiter_split) {
    registry.add_pre_tokenizer("CharDelimiterSplit", make_delimiter);
}

} // namespace transformers::tokenizer
