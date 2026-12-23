#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Decoder make_ctc(const json & config) {
    return [pad = config.value("pad_token", "<pad>"), delimiter = config.value("word_delimiter_token", "|"), clean = config.value("cleanup", true)](Tokens tokens) {
        Tokens out;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i > 0 && tokens[i] == tokens[i - 1]) continue;
            std::string t = replace_text(tokens[i], pad, "");
            if (clean) t = replace_text(cleanup(std::move(t)), delimiter, " ");
            if (!t.empty()) out.push_back(std::move(t));
        }
        return out;
    };
}

} // namespace

TFCPP_REGISTER(ctc) {
    registry.add_decoder("CTC", make_ctc);
}

} // namespace transformers::tokenizer
