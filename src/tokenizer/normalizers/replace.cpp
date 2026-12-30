#include "tokenizer/registry.h"

#include <algorithm>

namespace transformers::tokenizer {

unicode::Regex make_pattern(const json & pattern) {
    if (pattern.is_string()) return unicode::Regex::literal(pattern.get<std::string>());
    if (pattern.contains("Regex")) return unicode::Regex(pattern["Regex"].get<std::string>());
    if (pattern.contains("String")) return unicode::Regex::literal(pattern["String"].get<std::string>());
    throw Error("tokenizer.json has an unknown kind of pattern: " + pattern.dump());
}

namespace {

Normalizer make_replace(const json & config) {
    return [pattern = make_pattern(config.at("pattern")), content = config.at("content").get<std::string>()](AlignedText & text) {
        std::vector<unicode::Regex::Match> matches;
        unicode::Regex::Matcher(pattern).find_all(text.text, matches, true);
        if (matches.empty() || text.text.empty()) return;
        Rewriter out(text);
        size_t   at = 0;
        for (const auto & m : matches) {
            out.copy(at, m.start);
            if (!content.empty()) out.add(content, m.end > m.start ? m.end - 1 : std::min(m.start, text.text.size() - 1));
            at = m.end;
        }
        out.copy(at, text.text.size());
        out.finish();
    };
}

Decoder make_decoder(const json & config) {
    // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks): the std::function has it
    return [step = make_replace(config)](Tokens tokens) {
        for (auto & t : tokens) {
            AlignedText text;
            text.text = std::move(t);
            step(text);
            t = std::move(text.text);
        }
        return tokens;
    };
}

} // namespace

TFCPP_REGISTER(replace) {
    registry.add_normalizer("Replace", make_replace);
    registry.add_decoder("Replace", make_decoder);
}

} // namespace transformers::tokenizer
