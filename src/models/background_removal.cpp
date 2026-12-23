#include "core/register.h"
#include "math/softmax.h"
#include "models/common/single_graph.h"
#include "transformers/error.h"
#include "utils/tensor_conversion.h"

#include <algorithm>

namespace transformers {

namespace {

class Matting final : public BackgroundRemovalModel {
public:
    explicit Matting(ModelContext & context) : graph_(context) {}
    Tensor foreground(const ValueMap & images) override {
        Tensor      out   = graph_.run_images(images, { graph_.outputs().at(0).name.c_str() });
        const Shape shape = out.shape();
        if (shape.size() != 4 || shape[1] != 1) throw Error("expected one mask for each image");
        float *      x     = out.as<float>();
        const size_t count = out.count();
        // Some graphs end with a sigmoid, and others do not.
        if (std::any_of(x, x + count, [](float v) { return v < -1e-5f || v > 1 + 1e-5f; })) std::transform(x, x + count, x, math::sigmoid);
        return view(out, { shape[0], shape[2], shape[3] });
    }

private:
    SingleGraph graph_;
};

bool removes_background(const ModelContext & c) {
    if (c.has_type({ "modnet", "isnet", "birefnet", "ben", "u2net" }) || c.has_architecture("BriaRMBG") || c.has_architecture("BiRefNet")) return true;
    return c.has_type({ "swin" }) && !c.config().contains("architectures") && !c.config().contains("id2label"); // BiRefNet_lite
}

} // namespace

TFCPP_REGISTER(background_removal_models) {
    registry.add<BackgroundRemovalModel>({
        "background removal",
        [](const ModelContext & c) { return c.has_graph("model") && removes_background(c); },
        [](ModelContext & c) { return std::make_unique<Matting>(c); },
    });
}

} // namespace transformers
