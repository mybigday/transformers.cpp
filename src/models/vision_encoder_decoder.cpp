#include "core/register.h"
#include "models/common/encoder_decoder.h"
#include "utils/json.h"
#include "utils/string.h"

namespace transformers {

namespace {

// An encoder for images with a decoder for text: ViT with GPT-2, TrOCR, Donut and Nougat
class VisionEncoderDecoder final : public VisionSeq2SeqModel {
public:
    explicit VisionEncoderDecoder(ModelContext & context) : model_(context) {
        const auto * encoder = find_object(context.config(), "encoder");
        donut_               = encoder && starts_with(string_or(*encoder, "model_type"), "donut");
    }

    ValueMap                  encode(const ValueMap & images) const override { return model_.encode(images); }
    const Decoder &           decoder() const override { return model_.decoder(); }
    const GenerationOptions & defaults() const override { return model_.defaults(); }
    int64_t                   start() const override { return model_.start(); }
    bool                      prompt_replaces_start() const override { return donut_; }

private:
    EncoderDecoder model_;
    bool           donut_;
};

} // namespace

TFCPP_REGISTER(vision_encoder_decoder) {
    registry.add<VisionSeq2SeqModel>({
        "vision-encoder-decoder",
        [](const ModelContext & c) { return c.has_type({ "vision-encoder-decoder" }) && EncoderDecoder::matches(c); },
        [](ModelContext & c) { return std::make_unique<VisionEncoderDecoder>(c); },
    });
}

} // namespace transformers
