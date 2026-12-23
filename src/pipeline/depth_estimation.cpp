#include "core/register.h"
#include "processor/image_transforms.h"
#include "transformers/error.h"
#include "transformers/models.h"

#include <algorithm>

namespace transformers {

namespace {

class DepthEstimator final : public Pipeline<DepthEstimation> {
public:
    explicit DepthEstimator(ModelContext & context) : processor_(context.processor()), model_(context.load<DepthEstimationModel>()) {}

    std::vector<Output> run_batch(const std::vector<Image> & inputs, const Options &) override {
        std::vector<Output> out;
        for (const auto & image : inputs) {
            const Tensor small = model_->depth(processor_->image_processor()({ image }));
            const auto   w = static_cast<size_t>(image.width), h = static_cast<size_t>(image.height);
            Output       o;
            o.depth = Tensor::uninitialized(DType::f32, { image.height, image.width });
            float * x = o.depth.as<float>();
            math::interpolate(small.as<float>(), static_cast<size_t>(small.shape()[2]), static_cast<size_t>(small.shape()[1]), x, w, h, true);
            const auto [low, high] = std::minmax_element(x, x + w * h);
            const float from = *low, scale = *high > *low ? 1 / (*high - *low) : 0;
            o.image = make_image(size_of(image), 1);
            for (size_t i = 0; i < w * h; ++i) o.image.pixels[i] = static_cast<uint8_t>((x[i] - from) * scale * 255);
            out.push_back(std::move(o));
        }
        return out;
    }

private:
    std::shared_ptr<const Processor>      processor_;
    std::unique_ptr<DepthEstimationModel> model_;
};

} // namespace

TFCPP_REGISTER(depth_estimation) {
    registry.add<DepthEstimation>({
        DepthEstimationModel::name,
        [](const ModelContext & c) { return c.supports<DepthEstimationModel>(); },
        [](ModelContext & c) { return std::make_unique<DepthEstimator>(c); },
    });
}

} // namespace transformers
