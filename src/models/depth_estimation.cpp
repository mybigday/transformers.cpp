#include "core/register.h"
#include "models/common/single_graph.h"
#include "transformers/error.h"
#include "utils/tensor_conversion.h"

namespace transformers {

namespace {

class DepthEstimator final : public DepthEstimationModel {
public:
    explicit DepthEstimator(ModelContext & context) : graph_(context) {}
    Tensor depth(const ValueMap & images) override {
        const Tensor out   = graph_.run_images(images, { "predicted_depth" });
        const Shape  shape = out.shape();
        if (shape.size() < 3) throw Error("expected one map of depths for each image");
        return view(out, { shape[0], shape[shape.size() - 2], shape.back() }); // some have a dimension for channels
    }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(depth_estimation_models) {
    registry.add<DepthEstimationModel>({
        "ForDepthEstimation",
        [](const ModelContext & c) { return c.has_graph("model") && (c.has_architecture("ForDepthEstimation") || c.has_type({ "chmv2", "depth_anything", "depth_pro", "metric3d", "metric3dv2" })); },
        [](ModelContext & c) { return std::make_unique<DepthEstimator>(c); },
    });
}

} // namespace transformers
