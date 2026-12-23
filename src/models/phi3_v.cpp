#include "core/register.h"
#include "models/common/encoder_feature_cache.h"
#include "models/common/multimodal_model.h"
#include "transformers/error.h"

namespace transformers {

namespace {

// The graph that makes the embeddings also puts the features of images into them, where ids are negative.
class Phi3V final : public MultimodalLanguageModel {
public:
    explicit Phi3V(ModelContext & context)
        : graphs_(load(context)), size_(context.config().value("hidden_size", int64_t(0))),
          decoder_(graphs_, context.config(), "decoder",
                   [graphs = graphs_, size = size_](const std::vector<int64_t> & ids, size_t sequences, size_t, const ValueMap &) {
                       return embed(*graphs, ids, sequences, make_value(Tensor(DType::f32, { 0, size })));
                   }),
          defaults_(generation_defaults(context)) {
        image_token_ = context.tokenizer()->token_to_id("<|image|>").value_or(-1);
    }

    Prompt encode(const ValueMap & inputs, DecoderCache * cache) const override {
        Prompt out{ ids_of(inputs), {} };
        if (!inputs.count("pixel_values")) return out;
        const Tensor         features = encode_features(graphs_, "vision", "image_features", { inputs }, cache);
        std::vector<int64_t> ids      = out.ids;
        size_t               places   = 0;
        for (auto & id : ids) {
            if (id != image_token_) continue;
            id = -id;
            ++places;
        }
        if (places != static_cast<size_t>(features.shape()[0])) throw Error("the prompt has " + std::to_string(places) + " tokens for images, but the model made " + std::to_string(features.shape()[0]) + " features");
        out.context["inputs_embeds"] = embed(*graphs_, ids, 1, make_value(features));
        return out;
    }

    const Decoder &           decoder() const override { return decoder_; }
    const GenerationOptions & defaults() const override { return defaults_; }

private:
    static ValuePtr embed(const Model & graphs, const std::vector<int64_t> & ids, size_t sequences, const ValuePtr & features) {
        const auto rows = static_cast<int64_t>(sequences);
        return graphs.run("embed", { { "input_ids", make_value(Tensor::from(DType::i64, { rows, static_cast<int64_t>(ids.size()) / rows }, ids)) }, { "image_features", features } }).at("inputs_embeds");
    }

    static std::shared_ptr<Model> load(ModelContext & context) {
        SessionOptions session = context.options().session;
        if (session.last_position_of.empty()) session.last_position_of = "logits";
        return context.model({ { "decoder", "model" }, { "embed", "prepare_inputs_embeds" }, { "vision", "vision_encoder" } }, session);
    }

    std::shared_ptr<Model> graphs_;
    int64_t                size_, image_token_ = -1;
    Decoder                decoder_;
    GenerationOptions      defaults_;
};

} // namespace

TFCPP_REGISTER(phi3_v) {
    registry.add<MultimodalLanguageModel>({
        "phi3_v",
        [](const ModelContext & c) { return c.has_type({ "phi3_v" }) && c.has_graph("model") && c.has_graph("prepare_inputs_embeds") && c.has_graph("vision_encoder"); },
        [](ModelContext & c) { return std::make_unique<Phi3V>(c); },
    });
}

} // namespace transformers
