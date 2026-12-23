#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_split(const json & config) {
    const bool invert   = config.value("invert", false);
    const auto behavior = make_behavior(config.at("behavior").get<std::string>());
    return [=, pattern = make_pattern(config.at("pattern"))](Pieces & pieces) { split_regex(pieces, pattern, invert, behavior); };
}

} // namespace

TFCPP_REGISTER(split) {
    registry.add_pre_tokenizer("Split", make_split);
}

} // namespace transformers::tokenizer
