#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

#include <algorithm>
#include <iterator>

namespace transformers::tokenizer {

namespace {

// Where each run of one script begins: the first character << 8 | a number for the script. 0 is for
// characters that go with any script. Written by tools/unicode_scripts.py.
constexpr uint32_t kScripts[] = {
#include "tokenizer/pre_tokenizers/unicode_scripts.inc"
};

uint32_t script_of(char32_t c) {
    const auto next = std::upper_bound(std::begin(kScripts), std::end(kScripts), static_cast<uint32_t>(c) << 8 | 0xff);
    return next == std::begin(kScripts) ? 0 : *(next - 1) & 0xff;
}

// A piece for each run of one script. As in the original, what comes before the first character that
// has a script is dropped.
PreTokenizer make_unicode_scripts(const json &) {
    return [](Pieces & pieces) {
        std::vector<Range> out;
        for (const Range & piece : pieces.ranges) {
            uint32_t last = 0;
            for (size_t at = piece.start; at < piece.end; at += unicode::length(pieces.text.text[at])) {
                const uint32_t script = script_of(unicode::at(pieces.text.text, at));
                if (script == 0 || script == last) continue;
                if (last != 0) out.back().end = at;
                out.push_back({ at, piece.end });
                last = script;
            }
        }
        pieces.ranges = std::move(out);
    };
}

} // namespace

TFCPP_REGISTER(unicode_scripts) {
    registry.add_pre_tokenizer("UnicodeScripts", make_unicode_scripts);
}

} // namespace transformers::tokenizer
