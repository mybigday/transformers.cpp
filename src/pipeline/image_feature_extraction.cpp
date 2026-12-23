#include "core/register.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/tensor_conversion.h"

namespace transformers {

namespace {

class ImageFeatures final : public Pipeline<ImageFeatureExtraction> {
public:
    explicit ImageFeatures(ModelContext & context) : processor_(context.processor()), model_(context.load<ImageModel>()) {}

    std::vector<Tensor> run_batch(const std::vector<Image> & inputs, const Options & options) override {
        std::vector<Tensor> out;
        for (const auto & image : inputs) {
            const auto     features = model_->features(processor_->image_processor()({ image }));
            const Tensor & wanted   = options.pool ? features.pooled : features.hidden_states;
            if (wanted.dtype() == DType::undefined) throw Error(options.pool ? "the model does not make one vector for an image" : "the model only makes one vector for an image (pool)");
            out.push_back(view(wanted, Shape(wanted.shape().begin() + 1, wanted.shape().end())));
        }
        return out;
    }

private:
    std::shared_ptr<const Processor> processor_;
    std::unique_ptr<ImageModel>      model_;
};

} // namespace

TFCPP_REGISTER(image_feature_extraction) {
    registry.add<ImageFeatureExtraction>({
        ImageModel::name,
        [](const ModelContext & c) { return c.supports<ImageModel>(); },
        [](ModelContext & c) { return std::make_unique<ImageFeatures>(c); },
    });
}

} // namespace transformers
