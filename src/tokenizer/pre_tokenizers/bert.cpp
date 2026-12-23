#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_bert(const json &) {
    return [](Pieces & pieces) {
        split_characters(pieces, unicode::is_whitespace, Behavior::removed);
        split_characters(pieces, unicode::is_bert_punctuation, Behavior::isolated);
    };
}

} // namespace

TFCPP_REGISTER(bert_pre_tokenizer) {
    registry.add_pre_tokenizer("BertPreTokenizer", make_bert);
}

} // namespace transformers::tokenizer
