#include "models/common/check_speech_options.h"
#include "models/common/hotwords.h"
#include "core/register.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/json.h"

#include <algorithm>

namespace transformers {

namespace {

// Moonshine: generates text as Whisper does, but from the audio itself, of any length up to about 30 seconds.
class Moonshine final : public SpeechSeq2SeqModel {
public:
    explicit Moonshine(ModelContext & context)
        : tokenizer_(context.tokenizer()), graphs_(load(context)), decoder_(graphs_, context.config()), rate_(static_cast<size_t>(context.processor()->feature_extractor().sampling_rate())) {
        defaults_ = GenerationOptions::from_json(context.json("generation_config.json")).with_defaults(GenerationOptions::from_json(context.config()));
        start_    = find_integer(context.config(), { "decoder_start_token_id" }).value_or(1);
        if (!defaults_.eos_token_id) defaults_.eos_token_id = { 2 };
    }

    size_t window() const override { return 30 * rate_; }

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override {
        check_only_transcribes(options, "moonshine");
        return std::make_unique<Generation>(*this, options);
    }

private:
    class Generation final : public Stream {
    public:
        Generation(const Moonshine & model, const AutomaticSpeechRecognition::Options & options) : model_(model), options_(options.with_defaults(model.defaults_)), limited_(options.max_new_tokens.has_value()) {
            add_hotwords(options_, options, model.tokenizer_);
        }

        std::vector<Token> generate(const ValueMap & features, size_t samples, const OnTokens & on_tokens) override {
            const ValueMap context{ { "encoder_hidden_states", model_.graphs_->run("encoder", features, { "last_hidden_state" }).at("last_hidden_state") } };
            // As the paper does it: 6 tokens for each second, to end what repeats itself.
            if (!limited_) options_.max_new_tokens = std::max<size_t>(1, samples * 6 / model_.rate_);
            const auto result = transformers::generate(model_.decoder_, { { model_.start_ } }, options_, [&](size_t, int64_t id) {
                return on_tokens({ id }) ? std::nullopt : std::optional<FinishReason>(FinishReason::cancelled);
            }, model_.tokenizer_, nullptr, context).at(0);
            if (result.finish != FinishReason::stop) finish_ = result.finish;
            std::vector<Token> out;
            for (const int64_t id : result.ids) out.push_back({ id, std::nullopt });
            return out;
        }

        FinishReason finish() const override { return finish_; }

    private:
        const Moonshine & model_;
        GenerationOptions options_;
        bool              limited_;
        FinishReason      finish_ = FinishReason::stop;
    };

    static std::shared_ptr<Model> load(ModelContext & context) {
        SessionOptions session = context.options().session;
        if (session.last_position_of.empty()) session.last_position_of = "logits";
        return context.model({ { "encoder", "encoder_model" }, { "decoder", "decoder_model_merged" } }, session);
    }

    std::shared_ptr<const Tokenizer> tokenizer_; // for logits processors
    std::shared_ptr<Model>           graphs_;
    Decoder                          decoder_;
    size_t                           rate_;
    GenerationOptions                defaults_;
    int64_t                          start_ = 1;
};

} // namespace

TFCPP_REGISTER(moonshine) {
    registry.add<SpeechSeq2SeqModel>({
        "moonshine",
        [](const ModelContext & c) { return c.model_type() == "moonshine"; },
        [](ModelContext & c) { return std::make_unique<Moonshine>(c); },
    });
}

} // namespace transformers
