#include "core/register.h"
#include "models/common/single_graph.h"

namespace transformers {

namespace {

// One map for each label, such as SegFormer
class SemanticSegmentation final : public ImageSegmentationModel {
public:
    explicit SemanticSegmentation(ModelContext & context) : graph_(context) {}
    Logits logits(const ValueMap & images) override { return { {}, graph_.run_images(images, { "logits" }) }; }

private:
    SingleGraph graph_;
};

// One map for each object: DETR and MaskFormer
class UniversalSegmentation final : public ImageSegmentationModel {
public:
    explicit UniversalSegmentation(ModelContext & context) : graph_(context) {}
    Logits logits(const ValueMap & images) override {
        const ValueMap out = graph_.run_images(images);
        return { SingleGraph::get(out, { "class_queries_logits", "logits" }), SingleGraph::get(out, { "masks_queries_logits", "pred_masks" }) };
    }

private:
    SingleGraph graph_;
};

bool is_universal(const ModelContext & c) {
    return (c.has_type({ "detr", "conditional_detr" }) && c.has_architecture("ForSegmentation")) || c.has_type({ "maskformer", "mask2former" });
}

} // namespace

TFCPP_REGISTER(image_segmentation_models) {
    registry.add<ImageSegmentationModel>({
        "ForSemanticSegmentation",
        [](const ModelContext & c) { return c.has_architecture("ForSemanticSegmentation") && !is_universal(c) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<SemanticSegmentation>(c); },
    });
    registry.add<ImageSegmentationModel>({
        "ForUniversalSegmentation",
        [](const ModelContext & c) { return is_universal(c) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<UniversalSegmentation>(c); },
    });
}

} // namespace transformers
