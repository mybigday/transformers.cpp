#include "core/register.h"
#include "models/common/single_graph.h"
#include "transformers/error.h"
#include "utils/json.h"

// Models that make features of images, such as ViT
namespace transformers {

namespace {

class ImageEncoder final : public ImageModel {
public:
    explicit ImageEncoder(ModelContext & context) : graph_(context, context.has_graph("vision_model") ? "vision_model" : "model") {}

    Features features(const ValueMap & images) override {
        const ValueMap out = graph_.run_images(images);
        Features       f{ SingleGraph::find(out, { "last_hidden_state", "logits", "image_embeds" }), SingleGraph::find(out, { "pooler_output", "image_embeds" }) };
        if (f.hidden_states.dtype() == DType::undefined && f.pooled.dtype() == DType::undefined) throw Error("the model has no output 'last_hidden_state'");
        return f;
    }

private:
    SingleGraph graph_;
};

// Whether the processor is for images
bool reads_images(const ModelContext & c) {
    const auto processor = c.json("preprocessor_config.json"), combined = c.json("processor_config.json");
    return processor.contains("image_processor_type") || processor.contains("image_mean") || combined.contains("image_processor");
}

} // namespace

TFCPP_REGISTER(image_encoder_models) {
    registry.add<ImageModel>({
        "image encoder",
        [](const ModelContext & c) { return reads_images(c) && (c.has_graph("vision_model") || c.has_graph("model")); },
        [](ModelContext & c) { return std::make_unique<ImageEncoder>(c); },
    });
}

} // namespace transformers
