#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Decoder make_bpe(const json & config) {
    return [suffix = config.value("suffix", "</w>")](Tokens tokens) {
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = replace_text(std::move(tokens[i]), suffix, i + 1 == tokens.size() ? "" : " ");
        return tokens;
    };
}

} // namespace

TFCPP_REGISTER(bpe_decoder) {
    registry.add_decoder("BPEDecoder", make_bpe);
}

} // namespace transformers::tokenizer
