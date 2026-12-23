#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_digits(const json & config) {
    const auto behavior = config.value("individual_digits", false) ? Behavior::isolated : Behavior::contiguous;
    return [=](Pieces & pieces) { split_characters(pieces, unicode::is_number, behavior); };
}

} // namespace

TFCPP_REGISTER(digits) {
    registry.add_pre_tokenizer("Digits", make_digits);
}

} // namespace transformers::tokenizer
