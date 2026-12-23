#include "core/register.h"
#include "processor/image_transforms.h"
#include "transformers/error.h"
#include "transformers/models.h"

namespace transformers {

namespace {

class ImageToImageGenerator final : public Pipeline<ImageToImage> {
public:
    explicit ImageToImageGenerator(ModelContext & context) : processor_(context.processor()), model_(context.load<ImageToImageModel>()) {}

    std::vector<Image> run_batch(const std::vector<Image> & inputs, const Options &) override {
        std::vector<Image> out;
        for (const auto & image : inputs) {
            const ValueMap values = processor_->image_processor()({ image });
            const Shape    padded = values.at("pixel_values")->shape();
            const Tensor   x      = model_->reconstruct(values);
            const Shape    shape  = x.shape();
            if (shape.size() != 4 || shape[0] != 1 || (shape[1] != 1 && shape[1] != 3)) throw Error("expected one image");
            const Image all = to_image(x.as<float>(), { shape[3], shape[2] }, static_cast<int>(shape[1]), true);
            // Without the border that the processor adds
            out.push_back(crop(all, 0, 0, { image.width * shape[3] / padded[3], image.height * shape[2] / padded[2] }));
        }
        return out;
    }

private:
    std::shared_ptr<const Processor>   processor_;
    std::unique_ptr<ImageToImageModel> model_;
};

} // namespace

TFCPP_REGISTER(image_to_image) {
    registry.add<ImageToImage>({
        ImageToImageModel::name,
        [](const ModelContext & c) { return c.supports<ImageToImageModel>(); },
        [](ModelContext & c) { return std::make_unique<ImageToImageGenerator>(c); },
    });
}

} // namespace transformers
