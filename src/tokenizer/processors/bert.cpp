#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

PostProcessor make_bert(const json & config) {
    const auto    cls = PostProcessor::special(config.at("cls"), 0), sep = PostProcessor::special(config.at("sep"), 0);
    PostProcessor out;
    out.single = { cls, { 0, 0 }, sep };
    out.pair   = { cls, { 0, 0 }, sep, { 1, 1 }, PostProcessor::special(config.at("sep"), 1) };
    return out;
}

} // namespace

TFCPP_REGISTER(bert_processing) {
    registry.add_post_processor("BertProcessing", make_bert);
}

} // namespace transformers::tokenizer
