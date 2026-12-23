#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

std::string mark_of(const json & config) { return string_or(config, "replacement", "\xe2\x96\x81"); }

// "first", "always" or "never": when the mark is put before a text.
std::string prepend_scheme(const json & config) {
    return string_or(config, "prepend_scheme", config.value("add_prefix_space", true) ? "always" : "never");
}

PreTokenizer make_metaspace(const json & config) {
    const auto mark   = mark_of(config);
    const auto scheme = prepend_scheme(config);
    const bool splits = config.value("split", true);
    return [=](Pieces & pieces) {
        Rewriter           out(pieces.text);
        std::vector<Range> ranges;
        for (const Range & piece : pieces.ranges) {
            const auto s     = pieces[piece];
            size_t     start = out.size();
            const bool has   = s.substr(0, 1) == " " || s.substr(0, mark.size()) == mark;
            if (!has && (scheme == "always" || (scheme == "first" && pieces.is_first(piece)))) out.add(mark, piece.start);
            // A piece begins at each mark.
            for (size_t at = piece.start; at < piece.end;) {
                const bool space = pieces.text.text[at] == ' ';
                if (space || pieces.text.text.compare(at, mark.size(), mark) == 0) {
                    if (splits && out.size() > start) {
                        ranges.push_back({ start, out.size() });
                        start = out.size();
                    }
                    out.add(mark, at);
                    at += space ? 1 : mark.size();
                } else {
                    size_t end = at + 1;
                    while (end < piece.end && pieces.text.text[end] != ' ' && pieces.text.text[end] != mark[0]) ++end;
                    out.copy(at, end);
                    at = end;
                }
            }
            if (out.size() > start) ranges.push_back({ start, out.size() });
        }
        out.finish();
        pieces.ranges = std::move(ranges);
    };
}

Decoder make_decoder(const json & config) {
    const auto mark  = mark_of(config);
    const bool strip = prepend_scheme(config) != "never";
    return [=](Tokens tokens) {
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = replace_text(std::move(tokens[i]), mark, i == 0 && strip ? "" : " ");
        return tokens;
    };
}

} // namespace

TFCPP_REGISTER(metaspace) {
    registry.add_pre_tokenizer("Metaspace", make_metaspace);
    registry.add_decoder("Metaspace", make_decoder);
}

} // namespace transformers::tokenizer
