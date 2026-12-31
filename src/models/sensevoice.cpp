#include "models/common/ctc_model.h"
#include "models/common/check_speech_options.h"
#include "models/common/speech_language.h"
#include "core/register.h"
#include "transformers/error.h"
#include "utils/string.h"

namespace transformers {

namespace {

// CTC that is told the language, and whether to write numbers as digits. It says first what it hears: the language, a
// feeling, a kind of sound, and how it writes.
class SenseVoice final : public CtcModel {
public:
    explicit SenseVoice(ModelContext & context) : CtcModel(context), config_(context.config()), tokenizer_(context.tokenizer()) {}

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override {
        check_only_transcribes(options, "sensevoice", true);
        check_no_search(options, "sensevoice");
        ValueMap inputs{ { "language", choice("lid_dict", options.language.empty() ? config_.value("default_language", "auto") : language_code(options.language)) },
                         { "textnorm", choice("textnorm_dict", config_.value("default_textnorm", "woitn")) } };
        return CtcModel::begin(std::move(inputs), 4, [tokenizer = tokenizer_](int64_t id) {
            return tag_name(tokenizer->id_to_token(id)).value_or("");
        });
    }

private:
    // The dictionary also has keys that are not languages, such as "auto".
    std::string language_code(const std::string & language) const {
        if (const auto it = config_.find("lid_dict"); it != config_.end() && it->contains(language)) return language;
        try {
            return speech_language(language);
        } catch (const Error &) {
            return language; // choice() tells which ones there are
        }
    }

    ValuePtr choice(const char * dictionary, const std::string & key) const {
        const auto it = config_.find(dictionary);
        if (it == config_.end() || !it->contains(key)) {
            std::string known;
            if (it != config_.end()) {
                for (const auto & entry : it->items()) add_to_list(known, entry.key());
            }
            throw Error("the model does not know '" + key + "' (" + dictionary + "), only: " + known);
        }
        return make_value(Tensor::from<int64_t>(DType::i64, { 1 }, { it->at(key).get<int64_t>() }));
    }

    nlohmann::json                   config_;
    std::shared_ptr<const Tokenizer> tokenizer_;
};

} // namespace

TFCPP_REGISTER(sensevoice) {
    registry.add<AlignedSpeechModel>({
        "sensevoice",
        [](const ModelContext & c) { return c.model_type() == "sensevoice" && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<SenseVoice>(c); },
    });
}

} // namespace transformers
