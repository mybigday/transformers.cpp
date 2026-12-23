#include "core/register.h"
#include "transformers/error.h"
#include "transformers/models.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace {

using Pooling = FeatureExtraction::Pooling;

class TextFeatures final : public Pipeline<FeatureExtraction> {
public:
    explicit TextFeatures(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<TextModel>()) {}

    std::vector<Tensor> run_batch(const std::vector<TextInput> & inputs, const Options & options) override {
        if (inputs.empty()) return {};
        const ValueMap tokens_batch = encode_batch(*tokenizer_, inputs);
        const Tensor   hidden       = model_->hidden_states(tokens_batch);
        const Tensor   mask         = tokens_batch.at("attention_mask")->to_cpu();
        if (hidden.shape().size() == 2 && hidden.shape()[0] == mask.shape()[0]) return pooled_by_model(hidden, options.normalize);
        if (hidden.shape().size() != 3 || hidden.shape()[0] != mask.shape()[0] || hidden.shape()[1] != mask.shape()[1]) {
            throw Error("the model does not output a vector for each token");
        }
        const auto batch = static_cast<size_t>(hidden.shape()[0]), length = static_cast<size_t>(hidden.shape()[1]), size = static_cast<size_t>(hidden.shape()[2]);

        std::vector<Tensor> out;
        for (size_t row = 0; row < batch; ++row) {
            const int64_t *     attended = mask.as<int64_t>() + row * length;
            const float *       vectors  = hidden.as<float>() + row * length * size;
            std::vector<size_t> tokens; // without padding
            for (size_t i = 0; i < length; ++i) {
                if (attended[i]) tokens.push_back(i);
            }
            if (tokens.empty()) throw Error("there are no tokens in the text");
            if (options.pooling == Pooling::last_token) tokens.front() = tokens.back();
            if (options.pooling == Pooling::cls || options.pooling == Pooling::last_token) tokens.erase(tokens.begin() + 1, tokens.end());

            const bool   pooled = options.pooling != Pooling::none;
            const size_t rows   = pooled ? 1 : tokens.size();
            Tensor       result(DType::f32, pooled ? Shape{ static_cast<int64_t>(size) } : Shape{ static_cast<int64_t>(rows), static_cast<int64_t>(size) });
            float *      to = result.as<float>();
            if (options.pooling == Pooling::mean) {
                for (size_t j = 0; j < size; ++j) {
                    double sum = 0;
                    for (const size_t t : tokens) sum += vectors[t * size + j];
                    to[j] = static_cast<float>(sum / static_cast<double>(tokens.size()));
                }
            } else {
                for (size_t i = 0; i < rows; ++i) std::copy_n(vectors + tokens[i] * size, size, to + i * size);
            }
            for (size_t i = 0; options.normalize && i < rows; ++i) to_unit_length(to + i * size, size);
            out.push_back(std::move(result));
        }
        return out;
    }

private:
    static void to_unit_length(float * x, size_t size) {
        double sum = 0;
        for (size_t i = 0; i < size; ++i) sum += static_cast<double>(x[i]) * x[i];
        const double norm = std::max(std::sqrt(sum), 1e-12);
        for (size_t i = 0; i < size; ++i) x[i] = static_cast<float>(x[i] / norm);
    }

    static std::vector<Tensor> pooled_by_model(const Tensor & vectors, bool normalize) {
        const auto          size = static_cast<size_t>(vectors.shape()[1]);
        std::vector<Tensor> out;
        for (size_t row = 0; row < static_cast<size_t>(vectors.shape()[0]); ++row) {
            Tensor result(DType::f32, { vectors.shape()[1] });
            std::copy_n(vectors.as<float>() + row * size, size, result.as<float>());
            if (normalize) to_unit_length(result.as<float>(), size);
            out.push_back(std::move(result));
        }
        return out;
    }

    std::shared_ptr<const Tokenizer> tokenizer_;
    std::unique_ptr<TextModel>       model_;
};

} // namespace

TFCPP_REGISTER(feature_extraction) {
    registry.add<FeatureExtraction>({
        TextModel::name,
        [](const ModelContext & c) { return c.supports<TextModel>(); },
        [](ModelContext & c) { return std::make_unique<TextFeatures>(c); },
    });
}

} // namespace transformers
