#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_punctuation(const json & config) {
    const auto behavior = make_behavior(config.value("behavior", "Isolated"));
    return [=](Pieces & pieces) { split_characters(pieces, unicode::is_bert_punctuation, behavior); };
}

} // namespace

TFCPP_REGISTER(punctuation) {
    registry.add_pre_tokenizer("Punctuation", make_punctuation);
}

} // namespace transformers::tokenizer
