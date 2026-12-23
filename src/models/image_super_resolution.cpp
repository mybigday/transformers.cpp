#include "core/register.h"
#include "models/common/single_graph.h"

namespace transformers {

namespace {

class SuperResolution final : public ImageToImageModel {
public:
    explicit SuperResolution(ModelContext & context) : graph_(context) {}
    Tensor reconstruct(const ValueMap & images) override { return graph_.run_images(images, { "reconstruction" }); }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(image_super_resolution_models) {
    registry.add<ImageToImageModel>({
        "ForImageSuperResolution",
        [](const ModelContext & c) { return c.has_graph("model") && (c.has_architecture("ForImageSuperResolution") || c.has_type({ "swin2sr" })); },
        [](ModelContext & c) { return std::make_unique<SuperResolution>(c); },
    });
}

} // namespace transformers
