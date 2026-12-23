#include "transformers/phonemizer.h"

#include "transformers/error.h"

#ifdef TFCPP_PHONEMIS
#    include "utils/string.h"
#    include "utils/unicode.h"

#    include <phonemis/base/pipeline.h>

#    include <memory>
#    include <mutex>
#    include <optional>
#endif

namespace transformers {

#ifdef TFCPP_PHONEMIS

namespace {

std::string to_ipa(const std::u32string & phonemes, bool english) {
    std::string out;
    for (const char32_t c : phonemes) {
        const char * ipa = nullptr;
        switch (c) {
            case U'ʤ': ipa = "dʒ"; break;
            case U'ʧ': ipa = "tʃ"; break;
            case U'ʣ': ipa = "dz"; break;
            case U'ʥ': ipa = "dʑ"; break;
            case U'ʦ': ipa = "ts"; break;
            case U'ʨ': ipa = "tɕ"; break;
            case U'ꭧ': ipa = "ʈʂ"; break;
            default: break;
        }
        if (english && !ipa) {
            switch (c) {
                case U'A': ipa = "eɪ"; break;
                case U'I': ipa = "aɪ"; break;
                case U'O': ipa = "oʊ"; break;
                case U'Q': ipa = "əʊ"; break;
                case U'W': ipa = "aʊ"; break;
                case U'Y': ipa = "ɔɪ"; break;
                case U'T': ipa = "ɾ"; break;
                case U'ᵊ': ipa = "ə"; break;
                default: break;
            }
        }
        if (ipa) out += ipa;
        else unicode::append(out, c);
    }
    return out;
}

} // namespace

Phonemizer phonemis(const std::string & language, const std::filesystem::path & data, PhonemisOptions options) {
    struct State {
        std::mutex                          mutex; // the model has buffers of its own
        std::unique_ptr<phonemis::Pipeline> pipeline;
    };
    const auto file = [&](const std::string & name) -> std::optional<std::string> {
        const auto path = data / name;
        return std::filesystem::is_regular_file(path) ? std::optional<std::string>(path.string()) : std::nullopt;
    };
    const bool english = starts_with(language, "en-"), chinese = language == "zh";
    std::string model = "phonemizer_" + language + ".bin";
    for (char & c : model) c = c == '-' ? '_' : c;

    phonemis::Config config;
    config.lang                         = language;
    config.phonemizer.lang              = language;
    config.phonemizer.nn_model_filepath = file(model);
    config.phonemizer.lexicon_filepath  = file(!english ? "lexicon.json" : options.small_lexicon ? "lexicon_small.json" : "lexicon_full.json");
    if (!config.phonemizer.nn_model_filepath && !config.phonemizer.lexicon_filepath) throw Error("Phonemis has no lexicon and no model for '" + language + "' in '" + utf8(data) + "'");
    if (chinese || (english && options.tagger)) {
        const std::string name = chinese ? "segmenter.json" : "tagger.json";
        const auto        path = file(name);
        if (!path) throw Error("Phonemis needs " + name + " in '" + utf8(data) + "'");
        config.tagger.emplace();
        config.tagger->data_filepath = *path;
    }

    const auto state = std::make_shared<State>();
    try {
        state->pipeline = std::make_unique<phonemis::Pipeline>(config);
    } catch (const std::exception & e) {
        throw Error("Phonemis cannot be used for '" + language + "': " + e.what());
    }
    return [state, english, ipa = options.ipa](const std::string & text) {
        const std::lock_guard<std::mutex> lock(state->mutex);
        try {
            const std::u32string phonemes = (*state->pipeline)(std::string_view(text));
            if (ipa) return to_ipa(phonemes, english);
            std::string out;
            for (const char32_t c : phonemes) unicode::append(out, c);
            return out;
        } catch (const std::exception & e) {
            throw Error(std::string("Phonemis cannot read the text: ") + e.what());
        }
    };
}

#else

Phonemizer phonemis(const std::string &, const std::filesystem::path &, PhonemisOptions) { throw Error("this build has no Phonemis: it was made with TFCPP_PHONEMIS=OFF"); }

#endif

} // namespace transformers
