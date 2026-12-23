#include "core/register.h"
#include "math/standardize.h"
#include "transformers/registry.h"

#include <algorithm>
#include <memory>

namespace transformers {

namespace {

// For models that take the audio as it is: input_values [1, samples] and attention_mask.
class WaveformFeatureExtractor final : public FeatureExtractor {
public:
    WaveformFeatureExtractor(nlohmann::json config, bool normalize) : FeatureExtractor(std::move(config)), normalize_(this->config().value("do_normalize", normalize)) {}

protected:
    ValueMap extract(const std::vector<float> & samples, const FeatureOptions &) const override {
        const Shape shape{ 1, static_cast<int64_t>(samples.size()) };
        Tensor      values = Tensor::uninitialized(DType::f32, shape), mask = Tensor::uninitialized(DType::i64, shape);
        if (normalize_) {
            math::standardize(samples.data(), samples.size(), 1e-7, values.as<float>());
        } else {
            std::copy(samples.begin(), samples.end(), values.as<float>());
        }
        std::fill_n(mask.as<int64_t>(), samples.size(), 1);
        return { { "input_values", make_value(std::move(values)) }, { "attention_mask", make_value(std::move(mask)) } };
    }

private:
    bool normalize_;
};

} // namespace

TFCPP_REGISTER(waveform) {
    registry.add_feature_extractor("Wav2Vec2FeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<WaveformFeatureExtractor>(c, true); });
    registry.add_feature_extractor("MoonshineFeatureExtractor", [](const nlohmann::json & c) { return std::make_shared<WaveformFeatureExtractor>(c, false); });
}

} // namespace transformers
