#include "core/register.h"
#include "models/common/encoder_decoder.h"
#include "models/common/multimodal_model.h"
#include "transformers/error.h"

#include <algorithm>

namespace transformers {

namespace {

// Its encoder reads the features of the image and then the question, and its decoder writes the answer.
class Florence2 final : public MultimodalLanguageModel {
public:
    explicit Florence2(ModelContext & context) : model_(context, { { "embed", "embed_tokens" }, { "vision", "vision_encoder" } }) {}

    Prompt encode(const ValueMap & inputs, DecoderCache *) const override {
        const Model &       graphs = model_.graphs();
        std::vector<Tensor> parts;
        int64_t             rows = 0;
        if (inputs.count("pixel_values")) parts.push_back(features_of(run_encoder(graphs, "vision", inputs), "image_features"));
        parts.push_back(features_of(graphs.run("embed", { { "input_ids", make_value(Tensor::from(DType::i64, inputs.at("input_ids")->shape(), ids_of(inputs))) } }), "inputs_embeds"));
        for (const auto & p : parts) rows += p.shape()[0];
        Tensor  all = Tensor::uninitialized(DType::f32, { 1, rows, parts[0].shape()[1] });
        float * to  = all.as<float>();
        for (const auto & p : parts) to = std::copy_n(p.as<float>(), p.count(), to);
        const ValuePtr mask = make_value(to_integers(DType::i64, { 1, rows }, std::vector<int64_t>(static_cast<size_t>(rows), 1)));
        return { { model_.start() }, model_.encode({ { "inputs_embeds", make_value(std::move(all)) }, { "attention_mask", mask } }) };
    }

    const Decoder &           decoder() const override { return model_.decoder(); }
    const GenerationOptions & defaults() const override { return model_.defaults(); }

private:
    EncoderDecoder model_;
};

} // namespace

TFCPP_REGISTER(florence2) {
    registry.add<MultimodalLanguageModel>({
        "florence2",
        [](const ModelContext & c) { return c.has_type({ "florence2" }) && EncoderDecoder::matches(c) && c.has_graph("embed_tokens") && c.has_graph("vision_encoder"); },
        [](ModelContext & c) { return std::make_unique<Florence2>(c); },
    });
}

} // namespace transformers
