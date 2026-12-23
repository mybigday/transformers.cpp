#include "core/register.h"
#include "models/common/single_graph.h"
#include "utils/string.h"

namespace transformers {

namespace {

// Says how well texts fit to images: CLIP, SigLIP and others with both encoders in one graph.
class CLIP final : public ZeroShotImageClassificationModel {
public:
    explicit CLIP(ModelContext & context) : graph_(context), siglip_(starts_with(context.model_type(), "siglip")) {}

    Tensor logits(const ValueMap & images, const ValueMap & tokens) override {
        ValueMap values = images;
        values.insert(tokens.begin(), tokens.end());
        return graph_.run_images(values, { "logits_per_image" });
    }
    bool   independent() const override { return siglip_; }
    size_t text_length() const override { return siglip_ ? 64 : 0; } // it has only seen texts with padding

private:
    SingleGraph graph_;
    bool     siglip_;
};

} // namespace

TFCPP_REGISTER(clip) {
    registry.add<ZeroShotImageClassificationModel>({
        "clip",
        [](const ModelContext & c) { return c.has_type({ "align", "altclip", "blip", "chinese_clip", "clip", "jina_clip", "siglip", "siglip2" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<CLIP>(c); },
    });
}

} // namespace transformers
