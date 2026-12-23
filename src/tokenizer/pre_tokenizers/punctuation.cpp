#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

bool is_bert_punctuation(char32_t c) {
    if (c < 0x80) return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    return unicode::is_punctuation(c);
}

namespace {

PreTokenizer make_punctuation(const json & config) {
    const auto behavior = make_behavior(config.value("behavior", "Isolated"));
    return [=](Pieces & pieces) { split_characters(pieces, is_bert_punctuation, behavior); };
}

} // namespace

TFCPP_REGISTER(punctuation) {
    registry.add_pre_tokenizer("Punctuation", make_punctuation);
}

} // namespace transformers::tokenizer
