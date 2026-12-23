#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Decoder make_sequence(const json & config) {
    std::vector<Decoder> steps;
    for (const auto & c : config.at("decoders")) steps.push_back(Registry::builtin().decoder(c));
    const auto decode = [steps](Tokens tokens) {
        for (const auto & step : steps) tokens = step(std::move(tokens));
        return tokens;
    };
    const auto bytes = [steps](const std::string & token) -> std::optional<std::string> {
        for (const auto & step : steps) {
            if (!step.bytes) continue;
            if (auto out = step.bytes(token)) return out;
        }
        return std::nullopt;
    };
    return { decode, bytes };
}

} // namespace

TFCPP_REGISTER(decoder_sequence) {
    registry.add_decoder("Sequence", make_sequence);
}

} // namespace transformers::tokenizer
