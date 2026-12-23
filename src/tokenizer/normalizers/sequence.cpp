#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Normalizer make_sequence(const json & config) {
    std::vector<Normalizer> steps;
    for (const auto & c : config.at("normalizers")) steps.push_back(Registry::builtin().normalizer(c));
    return [steps](AlignedText & text) {
        for (const auto & step : steps) step(text);
    };
}

} // namespace

TFCPP_REGISTER(normalizer_sequence) {
    registry.add_normalizer("Sequence", make_sequence);
}

} // namespace transformers::tokenizer
