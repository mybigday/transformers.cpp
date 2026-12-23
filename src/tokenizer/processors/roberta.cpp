#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PostProcessor make_roberta(const json & config) {
    const auto    cls = PostProcessor::special(config.at("cls"), 0), sep = PostProcessor::special(config.at("sep"), 0);
    PostProcessor out;
    out.single = { cls, { 0, 0 }, sep };
    out.pair   = { cls, { 0, 0 }, sep, sep, { 1, 0 }, sep };
    if (config.value("trim_offsets", true)) out.trims.push_back({ config.value("add_prefix_space", true) });
    return out;
}

} // namespace

TFCPP_REGISTER(roberta_processing) {
    registry.add_post_processor("RobertaProcessing", make_roberta);
}

} // namespace transformers::tokenizer
