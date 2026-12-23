#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_sequence(const json & config) {
    std::vector<PreTokenizer> steps;
    for (const auto & c : config.at("pretokenizers")) steps.push_back(Registry::builtin().pre_tokenizer(c));
    return [steps](Pieces & pieces) {
        for (const auto & step : steps) step(pieces);
    };
}

} // namespace

TFCPP_REGISTER(pre_tokenizer_sequence) {
    registry.add_pre_tokenizer("Sequence", make_sequence);
}

} // namespace transformers::tokenizer
