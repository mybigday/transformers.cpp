#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PreTokenizer make_fixed_length(const json & config) {
    const size_t length = config.value("length", size_t(5));
    if (length == 0) throw Error("the length of FixedLength is 0");
    return [=](Pieces & pieces) {
        std::vector<Range> out;
        for (const Range & piece : pieces.ranges) {
            size_t count = 0;
            for (size_t at = piece.start; at < piece.end; at += unicode::length(pieces.text.text[at])) {
                if (count++ % length != 0) continue;
                if (count > 1) out.back().end = at;
                out.push_back({ at, piece.end });
            }
        }
        pieces.ranges = std::move(out);
    };
}

} // namespace

TFCPP_REGISTER(fixed_length) {
    registry.add_pre_tokenizer("FixedLength", make_fixed_length);
}

} // namespace transformers::tokenizer
