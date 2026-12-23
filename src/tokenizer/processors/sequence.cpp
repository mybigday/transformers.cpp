#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PostProcessor make_sequence(const json & config) {
    PostProcessor out;
    bool          found = false;
    for (const auto & c : config.at("processors")) {
        auto step = Registry::builtin().post_processor(c);
        out.trims.insert(out.trims.end(), step.trims.begin(), step.trims.end());
        if (string_or(c, "type") == "ByteLevel") continue; // adds no tokens
        if (found) throw Error("tokenizer.json has more than one template");
        found      = true;
        out.single = std::move(step.single);
        out.pair   = std::move(step.pair);
    }
    return out;
}

} // namespace

TFCPP_REGISTER(post_processor_sequence) {
    registry.add_post_processor("Sequence", make_sequence);
}

} // namespace transformers::tokenizer
