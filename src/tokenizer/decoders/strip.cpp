#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Decoder make_strip(const json & config) {
    return [content = config.at("content").get<std::string>(), start = config.value("start", size_t(0)), stop = config.value("stop", size_t(0))](Tokens tokens) {
        for (auto & t : tokens) {
            for (size_t i = 0; i < start && starts_with(t, content); ++i) t.erase(0, content.size());
            for (size_t i = 0; i < stop && remove_suffix(t, content); ++i) {}
        }
        return tokens;
    };
}

} // namespace

TFCPP_REGISTER(strip_decoder) {
    registry.add_decoder("Strip", make_strip);
}

} // namespace transformers::tokenizer
