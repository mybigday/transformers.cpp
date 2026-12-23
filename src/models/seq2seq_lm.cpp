#include "core/register.h"
#include "models/common/encoder_decoder.h"

// Models that read a text and write another one, such as T5, BART and Marian.
namespace transformers {

namespace {

class Seq2SeqLM final : public Seq2SeqLanguageModel {
public:
    explicit Seq2SeqLM(ModelContext & context) : model_(context) {}

    ValueMap                  encode(const ValueMap & tokens) const override { return model_.encode(tokens); }
    const Decoder &           decoder() const override { return model_.decoder(); }
    const GenerationOptions & defaults() const override { return model_.defaults(); }
    int64_t                   start() const override { return model_.start(); }

private:
    EncoderDecoder model_;
};

} // namespace

TFCPP_REGISTER(seq2seq_lm) {
    registry.add<Seq2SeqLanguageModel>({
        "encoder-decoder",
        [](const ModelContext & c) {
            return c.has_type({ "bart", "bigbird_pegasus", "blenderbot", "blenderbot-small", "encoder-decoder", "led", "longt5", "m2m_100", "marian", "mbart", "mt5",
                                               "mvp", "nllb-moe", "pegasus", "pegasus_x", "plbart", "switch_transformers", "t5", "umt5" }) &&
                   EncoderDecoder::matches(c);
        },
        [](ModelContext & c) { return std::make_unique<Seq2SeqLM>(c); },
    });
}

} // namespace transformers
