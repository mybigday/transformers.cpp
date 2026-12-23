#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

bool is_cjk(char32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
           (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B920 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

bool is_space(char32_t c) { return c == '\t' || c == '\n' || c == '\r' || unicode::is_whitespace(c); }
bool is_removed(char32_t c) { return c == 0 || c == 0xfffd || (unicode::is_control(c) && c != '\t' && c != '\n' && c != '\r'); }

template <class F> void for_each(AlignedText & text, F && f) {
    Rewriter   out(text);
    const auto s = out.source();
    for (size_t at = 0; at < s.size(); at += unicode::length(s[at])) f(out, unicode::at(s, at), at);
    out.finish();
}

Normalizer make_bert(const json & config) {
    const bool clean     = config.value("clean_text", true);
    const bool cjk       = config.value("handle_chinese_chars", true);
    const bool lowercase = config.value("lowercase", true);
    const bool strip     = config.contains("strip_accents") && config["strip_accents"].is_boolean() ? config["strip_accents"].get<bool>() : lowercase;
    return [=](AlignedText & text) {
        const bool ascii = unicode::is_ascii(text.text);
        for_each(text, [&](Rewriter & out, char32_t c, size_t at) {
            if (c > ' ' && c < 0x7f) return out.add(lowercase && ascii ? unicode::lowercase(c) : c, at);
            if (clean && is_removed(c)) return;
            const bool spaces = cjk && is_cjk(c);
            if (spaces) out.add(U' ', at);
            out.add(clean && is_space(c) ? U' ' : c, at);
            if (spaces) out.add(U' ', at);
        });
        if (ascii) return;
        if (strip) {
            decompose(text);
            for_each(text, [](Rewriter & out, char32_t c, size_t at) {
                if (c < 0x80 || !unicode::is_nonspacing_mark(c)) out.add(c, at);
            });
        }
        if (lowercase) {
            for_each(text, [](Rewriter & out, char32_t c, size_t at) {
                if (c == 0x130) out.add("i\xcc\x87", at);
                else out.add(unicode::lowercase(c), at);
            });
        }
    };
}

} // namespace

TFCPP_REGISTER(bert_normalizer) {
    registry.add_normalizer("BertNormalizer", make_bert);
}

} // namespace transformers::tokenizer
