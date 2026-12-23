#include "core/register.h"
#include "models/common/single_graph.h"

namespace transformers {

namespace {

class ImageClassifier final : public ImageClassificationModel {
public:
    explicit ImageClassifier(ModelContext & context) : graph_(context) {}
    Tensor logits(const ValueMap & images) override { return graph_.run_images(images, { "logits" }); }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(image_classification_models) {
    registry.add<ImageClassificationModel>({
        "ForImageClassification",
        [](const ModelContext & c) { return c.has_graph("model") && c.has_architecture("ForImageClassification"); },
        [](ModelContext & c) { return std::make_unique<ImageClassifier>(c); },
    });
}

} // namespace transformers
