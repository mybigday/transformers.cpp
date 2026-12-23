#include "tokenizer/registry.h"

#include <algorithm>

namespace transformers::tokenizer {

namespace {

enum class Form { nfc, nfd, nfkc, nfkd };

// Characters that the form does not change, and that do not change with what is before them. The ones
// after them may still combine with them. Not all of these: only ranges that are common in text.
bool is_inert(char32_t c, Form form) {
    if (c < 0x80) return true;
    if ((c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x1f300 && c <= 0x1f64f) || c == 0x3001 || c == 0x3002) return true;
    const bool composed = form == Form::nfc || form == Form::nfkc, canonical = form == Form::nfc || form == Form::nfd;
    if (composed && ((c >= 0xac00 && c <= 0xd7a3) || (c >= 0x3041 && c <= 0x3096) || (c >= 0x30a1 && c <= 0x30fa) || (c >= 0x400 && c <= 0x482))) return true;
    if (canonical && ((c >= 0xff01 && c <= 0xff5e) || (c >= 0x2010 && c <= 0x2027))) return true;
    return form == Form::nfc && c < 0x300;
}

using Changes = std::vector<Rewriter::Change>;

void decompose(std::string_view s, bool compatible, Changes & out) {
    unicode::Text parts;
    std::vector<std::pair<int, Rewriter::Change>> marks; // sorted by class once a character without one comes
    const auto flush = [&] {
        std::stable_sort(marks.begin(), marks.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        for (const auto & m : marks) out.push_back(m.second);
        marks.clear();
    };
    for (size_t at = 0; at < s.size(); at += unicode::length(s[at])) {
        parts.clear();
        unicode::decompose(unicode::at(s, at), compatible, parts);
        for (size_t i = 0; i < parts.size(); ++i) {
            const Rewriter::Change change{ parts[i], i > 0 };
            const int              combining = unicode::combining_class(parts[i]);
            if (combining == 0) {
                flush();
                out.push_back(change);
            } else {
                marks.push_back({ combining, change });
            }
        }
    }
    flush();
}

void compose(Changes & text) {
    size_t starter = text.size(), kept = 0; // text.size(): none yet
    int    last = 0;                        // class of what is between the starter and here; 0: nothing
    for (size_t i = 0; i < text.size(); ++i) {
        const auto change    = text[i];
        const int  combining = unicode::combining_class(change.c);
        if (starter < kept && (last == 0 || last < combining)) {
            if (const auto c = unicode::compose(text[starter].c, change.c)) {
                text[starter] = { *c, text[starter].extra + change.extra - 1 };
                continue;
            }
        }
        if (combining == 0) starter = kept;
        last         = combining;
        text[kept++] = change;
    }
    text.resize(kept);
}

void apply(AlignedText & text, Form form) {
    const std::string & s = text.text;
    // The last inert character before others is not skipped: they may combine with it.
    const auto skip = [&](size_t from) {
        size_t last = from;
        for (size_t at = from; at < s.size(); at += unicode::length(s[at])) {
            if (!is_inert(unicode::at(s, at), form)) return last;
            last = at;
        }
        return s.size();
    };
    size_t at = skip(0);
    if (at == s.size()) return;

    Rewriter out(text);
    out.copy(0, at);
    Changes changes;
    while (at < s.size()) {
        size_t end = at + unicode::length(s[at]);
        while (end < s.size() && !is_inert(unicode::at(s, end), form)) end += unicode::length(s[end]);
        changes.clear();
        decompose(std::string_view(s).substr(at, end - at), form == Form::nfkc || form == Form::nfkd, changes);
        if (form == Form::nfc || form == Form::nfkc) compose(changes);
        out.add(changes, at);
        at = skip(end);
        out.copy(end, at);
    }
    out.finish();
}

template <Form form> Normalizer make_form(const json &) {
    return [](AlignedText & text) { apply(text, form); };
}

Normalizer make_lowercase(const json &) {
    return [](AlignedText & text) {
        if (unicode::is_ascii(text.text)) {
            for (char & c : text.text) c = static_cast<char>(unicode::lowercase(static_cast<char32_t>(c)));
            return;
        }
        Rewriter   out(text);
        const auto s = out.source();
        for (size_t at = 0; at < s.size(); at += unicode::length(s[at])) {
            const char32_t c = unicode::at(s, at);
            if (c == 0x130) out.add("i\xcc\x87", at);
            else out.add(unicode::lowercase(c), at);
        }
        out.finish();
    };
}

// The cleaning of Google's NMT models: no control characters, and only one kind of space.
Normalizer make_nmt(const json &) {
    return [](AlignedText & text) {
        Rewriter   out(text);
        const auto s = out.source();
        for (size_t at = 0; at < s.size(); at += unicode::length(s[at])) {
            const char32_t c = unicode::at(s, at);
            if ((c >= 1 && c <= 8) || c == 0xb || (c >= 0xe && c <= 0x1f) || c == 0x7f || c == 0x8f || c == 0x9f) continue;
            const bool space = c == 9 || c == 0xa || c == 0xc || c == 0xd || c == 0x1680 || (c >= 0x200b && c <= 0x200f) || c == 0x2028 || c == 0x2029 ||
                               c == 0x2581 || c == 0xfeff || c == 0xfffd;
            out.add(space ? U' ' : c, at);
        }
        out.finish();
    };
}

} // namespace

void decompose(AlignedText & text) { apply(text, Form::nfd); }

TFCPP_REGISTER(unicode_normalizers) {
    registry.add_normalizer("NFC", make_form<Form::nfc>);
    registry.add_normalizer("NFD", make_form<Form::nfd>);
    registry.add_normalizer("NFKC", make_form<Form::nfkc>);
    registry.add_normalizer("NFKD", make_form<Form::nfkd>);
    registry.add_normalizer("Lowercase", make_lowercase);
    registry.add_normalizer("Nmt", make_nmt);
}

} // namespace transformers::tokenizer
