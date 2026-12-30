#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Normalizer make_prepend(const json & config) {
    return [prefix = config.at("prepend").get<std::string>()](AlignedText & text) {
        if (text.text.empty()) return; // it stays empty, also when a normalizer before this one made it so
        Rewriter out(text);
        out.add(prefix, 0);
        out.copy(0, text.text.size());
        out.finish();
    };
}

} // namespace

TFCPP_REGISTER(prepend) {
    registry.add_normalizer("Prepend", make_prepend);
}

} // namespace transformers::tokenizer
