#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

Normalizer make_strip(const json & config) {
    const bool left = config.value("strip_left", true), right = config.value("strip_right", true);
    return [=](AlignedText & text) {
        const std::string & s     = text.text;
        size_t              start = 0, end = s.size();
        while (left && start < end && unicode::is_whitespace(unicode::at(s, start))) start += unicode::length(s[start]);
        while (right && end > start) {
            size_t last = end - 1;
            while (unicode::is_continuation(s[last])) --last;
            if (!unicode::is_whitespace(unicode::at(s, last))) break;
            end = last;
        }
        if (start == 0 && end == s.size()) return;
        Rewriter out(text);
        out.copy(start, end);
        out.finish();
    };
}

Normalizer make_strip_accents(const json &) {
    return [](AlignedText & text) {
        if (unicode::is_ascii(text.text)) return;
        Rewriter   out(text);
        const auto s = out.source();
        for (size_t at = 0; at < s.size(); at += unicode::length(s[at])) {
            const char32_t c = unicode::at(s, at);
            if (!unicode::is_mark(c)) out.add(c, at);
        }
        out.finish();
    };
}

} // namespace

TFCPP_REGISTER(strip_normalizers) {
    registry.add_normalizer("Strip", make_strip);
    registry.add_normalizer("StripAccents", make_strip_accents);
}

} // namespace transformers::tokenizer
