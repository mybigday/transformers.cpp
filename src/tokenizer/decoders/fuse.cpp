#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Decoder make_fuse(const json &) {
    return [](Tokens tokens) {
        std::string out;
        for (const auto & t : tokens) out += t;
        return Tokens{ out };
    };
}

} // namespace

TFCPP_REGISTER(fuse) {
    registry.add_decoder("Fuse", make_fuse);
}

} // namespace transformers::tokenizer
