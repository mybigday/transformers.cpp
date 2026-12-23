#include "core/register.h"
#include "pipeline/common/generated_text.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/json.h"
#include "utils/string.h"

#include <type_traits>

namespace transformers {

namespace {

// The token of a language, which models write in different ways: "eng_Latn", "en_XX", or "__en__" for "en".
std::optional<int64_t> language_token(const Tokenizer & tokenizer, const std::string & language) {
    for (const auto & name : { "__" + language + "__", language }) {
        const auto id = tokenizer.token_to_id(name);
        if (id && tokenizer.is_special(*id)) return id;
    }
    return std::nullopt;
}

bool is_language(const std::string & token) {
    const auto lower = [&](size_t i) { return token[i] >= 'a' && token[i] <= 'z'; };
    const auto upper = [&](size_t i) { return token[i] >= 'A' && token[i] <= 'Z'; };
    if (token.size() == 8 && token[3] == '_') return lower(0) && lower(1) && lower(2) && upper(4) && lower(5); // of NLLB
    if (token.size() == 5 && token[2] == '_') return lower(0) && lower(1) && upper(3) && upper(4);             // of MBart
    return token.size() > 5 && starts_with(token, "__") && ends_with(token, "__") && lower(2);                 // of M2M100
}

template <class Task> class Text2TextGenerator final : public Pipeline<Task> {
public:
    using Options = typename Task::Options;
    using Output  = typename Task::Output;

    explicit Text2TextGenerator(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<Seq2SeqLanguageModel>()), config_(context.config()) {}

    std::vector<Output> run_all(const std::vector<std::string> & inputs, const Options & options) override {
        // What the model needs for this task: words before the text, and generation options.
        std::string       prefix   = string_or(config_, "prefix");
        GenerationOptions defaults = model_->defaults();
        const auto *      tasks    = find_object(config_, "task_specific_params");
        const auto *      own      = tasks ? find_object(*tasks, Task::name) : nullptr;
        std::optional<int64_t> source;
        if constexpr (std::is_same_v<Task, Translation>) {
            const auto & from = options.source_language, &to = options.target_language;
            if (!own && tasks) own = find_object(*tasks, ("translation_" + from + "_to_" + to).c_str());
            if (!own && !(from.empty() && to.empty())) {
                const auto unknown = [](const std::string & language) { return Error("the model does not know the language '" + language + "'"); };
                if (!from.empty() && !(source = language_token(*tokenizer_, from))) throw unknown(from);
                if (const auto target = language_token(*tokenizer_, to)) {
                    defaults.forced_bos_token_id = target;
                } else if (tokenizer_->token_to_id(">>" + to + "<<")) { // of Marian
                    prefix = ">>" + to + "<< " + prefix;
                } else if (!to.empty()) {
                    throw unknown(to);
                }
            }
        }
        if (own) {
            prefix   = string_or(*own, "prefix", prefix.c_str());
            defaults = GenerationOptions::from_json(*own).with_defaults(defaults);
        }
        const GenerationOptions all = options.with_defaults(with_end_token(defaults, *tokenizer_));

        std::vector<Output> out;
        const auto          make = [&](size_t i) {
            EncodeOptions encode;
            encode.truncation.max_length = tokenizer_->max_length();
            auto encoding                = tokenizer_->encode(prefix + inputs[i], std::nullopt, encode);
            if (source) replace_language(encoding, *source);
            const auto on_text = [&](const std::string & text) { return options.on_text(i, text); };
            return generate_text(*model_, tokenizer_, { model_->start() }, all, model_->encode(make_batch(*tokenizer_, { std::move(encoding) })), options.on_text ? on_text : std::function<bool(const std::string &)>());
        };
        for (size_t i = 0; i < inputs.size(); ++i) out.push_back(until_stopped([&] { return make(i); }));
        return out;
    }

private:
    // Puts the language of the text in the place of the default one, which the tokenizer adds.
    void replace_language(Encoding & encoding, int64_t language) const {
        for (size_t i = 0; i < encoding.size(); ++i) {
            if (!encoding.special_tokens_mask[i] || !is_language(tokenizer_->id_to_token(encoding.ids[i]))) continue;
            encoding.ids[i] = language;
            return;
        }
        throw Error("the model takes no source language");
    }

    std::shared_ptr<const Tokenizer>      tokenizer_;
    std::unique_ptr<Seq2SeqLanguageModel> model_;
    nlohmann::json                        config_;
};

template <class Task> Implementation<Task> implementation() {
    return {
        Seq2SeqLanguageModel::name,
        [](const ModelContext & c) { return c.supports<Seq2SeqLanguageModel>(); },
        [](ModelContext & c) { return std::make_unique<Text2TextGenerator<Task>>(c); },
    };
}

} // namespace

TFCPP_REGISTER(text2text_generation) {
    registry.add(implementation<Text2TextGeneration>());
    registry.add(implementation<Summarization>());
    registry.add(implementation<Translation>());
}

} // namespace transformers
