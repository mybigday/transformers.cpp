#include "core/register.h"
#include "transformers/models.h"

namespace transformers {

namespace {

class TextToAudioPipeline final : public Pipeline<TextToAudio> {
public:
    explicit TextToAudioPipeline(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<TextToAudioModel>()) {}

    std::vector<Audio> run_batch(const std::vector<std::string> & inputs, const Options & options) override {
        std::vector<Audio> out;
        for (const auto & text : inputs) out.push_back(model_->generate(model_->encode(*tokenizer_, text, options), options));
        return out;
    }

private:
    std::shared_ptr<const Tokenizer>  tokenizer_;
    std::unique_ptr<TextToAudioModel> model_;
};

} // namespace

ValueMap TextToAudioModel::encode(const Tokenizer & tokenizer, const std::string & given, const TextToAudio::Options & options) const {
    const auto [text, special_tokens] = prompt(given, options);
    if (special_tokens) return encode_batch(tokenizer, { text });
    EncodeOptions plain;
    plain.add_special_tokens = false;
    const auto  ids          = tokenizer.encode(text, std::nullopt, plain).ids;
    const Shape shape{ 1, static_cast<int64_t>(ids.size()) };
    return { { "input_ids", make_value(to_integers(DType::i64, shape, ids)) }, { "attention_mask", make_value(to_integers(DType::i64, shape, std::vector<int64_t>(ids.size(), 1))) } };
}

TFCPP_REGISTER(text_to_audio) {
    registry.add<TextToAudio>({
        TextToAudioModel::name,
        [](const ModelContext & c) { return c.supports<TextToAudioModel>(); },
        [](ModelContext & c) { return std::make_unique<TextToAudioPipeline>(c); },
    });
}

} // namespace transformers
