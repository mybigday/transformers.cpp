#include "transformers/phonemizer.h"

#include "transformers/error.h"

#ifdef TFCPP_PINYIN
#    include "utils/string.h"
#    include "utils/unicode.h"

#    include <cpp-pinyin2/core/Engine.h>
#    include <cpp-pinyin2/core/ToneSandhi.h>
#    include <cpp-pinyin2/ext/Registry.h>

#    include <memory>
#endif

namespace transformers {

#ifdef TFCPP_PINYIN

namespace v2 = cpp_pinyin::v2;

Phonemizer pinyin(const std::filesystem::path & dictionary, PinyinOptions options) {
    struct State {
        v2::Registry                registry; // outlives the engine
        std::unique_ptr<v2::Engine> engine;
    };
    const auto state = std::make_shared<State>();
    auto       path  = std::filesystem::absolute(dictionary).lexically_normal();
    if (!path.has_filename()) path = path.parent_path(); // it ended in a separator
    if (path.filename() != "mandarin") throw Error("the dictionary for pinyin must be the directory 'mandarin' of cpp-pinyin, not '" + utf8(path) + "'");
    auto open = v2::Engine::open(state->registry, path.parent_path(), "mandarin");
    if (!open) throw Error("cannot read the dictionary for pinyin: " + open.error().detail);
    state->engine = std::make_unique<v2::Engine>(std::move(open).value());

    const bool       numbers = options.tones == PinyinOptions::Tones::numbers;
    v2::EngineConfig config;
    config.style             = numbers ? v2::MandarinStyle::TONE3 : v2::MandarinStyle::TONE;
    config.includeCandidates = false;
    config.markNeutralAs5    = numbers;
    return [state, config, sandhi = numbers && options.sandhi](const std::string & given) {
        // It drops spaces, so it gets only what it can read.
        const auto          is_chinese = [](char32_t c) { return (c >= 0x4e00 && c <= 0x9fff) || c == U'〇'; };
        const unicode::Text text       = unicode::decode(given);
        std::string         out;
        for (size_t i = 0; i < text.size();) {
            if (!is_chinese(text[i])) {
                if (i && is_chinese(text[i - 1]) && unicode::is_word(text[i])) out += ' ';
                unicode::append(out, text[i++]);
                continue;
            }
            if (i && unicode::is_word(text[i - 1])) out += ' ';
            std::string run;
            for (; i < text.size() && is_chinese(text[i]); ++i) unicode::append(run, text[i]);
            auto answer = state->engine->query(run, config);
            if (!answer) throw Error("cannot make pinyin: " + answer.error().detail);
            v2::Result result = std::move(answer).value();
            if (sandhi) v2::applyMandarinToneSandhi(result);
            out += result.join(" ");
        }
        return out;
    };
}

#else

Phonemizer pinyin(const std::filesystem::path &, PinyinOptions) { throw Error("this build has no pinyin: it was made with TFCPP_PINYIN=OFF"); }

#endif

} // namespace transformers
