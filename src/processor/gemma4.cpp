#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "processor/standard_image.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace {

// Patches of an image that keeps its proportions and becomes as large as the model takes: pixel_values [images, patches,
// numbers of a patch], and image_position_ids [images, patches, 2], which are the column and the row, or -1 where there is
// no patch. num_soft_tokens [images] says how many tokens each image becomes.
class Gemma4ImageProcessor final : public StandardImageProcessor {
public:
    explicit Gemma4ImageProcessor(nlohmann::json json) : StandardImageProcessor(std::move(json)) {
        patch_ = find_integer(config(), { "patch_size" }).value_or(16);
        pool_  = find_integer(config(), { "pooling_kernel_size" }).value_or(3);
        most_  = find_integer(config(), { "max_soft_tokens" }).value_or(280);
        if (patch_ < 1 || pool_ < 1 || most_ < 1) throw Error("invalid configuration of Gemma4ImageProcessor");
        if (!config().contains("resample")) filter_ = math::Filter::bicubic;
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        if (images.empty()) throw Error("the image processor got no image");
        const int64_t        patches = most_ * pool_ * pool_, count = static_cast<int64_t>(images.size());
        const auto           side = static_cast<size_t>(patch_), size = side * side * 3;
        const Table          colours = table();
        Tensor               pixels(DType::f32, { count, patches, static_cast<int64_t>(size) });
        std::vector<int64_t> places(images.size() * static_cast<size_t>(patches) * 2, -1), tokens;
        for (size_t i = 0; i < images.size(); ++i) {
            check(images[i]);
            Image rgb = to_rgb(images[i]);
            if (filter_) rgb = resize(rgb, target(size_of(rgb)), *filter_);
            const size_t across = static_cast<size_t>(rgb.width) / side, all = across * (static_cast<size_t>(rgb.height) / side), first = i * static_cast<size_t>(patches);
            if (all > static_cast<size_t>(patches)) throw Error("the image is too large for the model");
            for (size_t p = 0; p < all; ++p) {
                write_patch(rgb, colours, p % across * side, p / across * side, side, false, pixels.as<float>() + (first + p) * size);
                places[(first + p) * 2]     = static_cast<int64_t>(p % across);
                places[(first + p) * 2 + 1] = static_cast<int64_t>(p / across);
            }
            tokens.push_back(static_cast<int64_t>(all) / (pool_ * pool_));
        }
        return { { "pixel_values", make_value(std::move(pixels)) }, { "image_position_ids", numbers({ count, patches, 2 }, places) }, { "num_soft_tokens", numbers({ count }, tokens) } };
    }

private:
    Size target(Size image) const {
        const double  w = static_cast<double>(image.width), h = static_cast<double>(image.height), by = std::sqrt(static_cast<double>(most_ * pool_ * pool_ * patch_ * patch_) / (h * w));
        const int64_t step = pool_ * patch_;
        const auto    side = [&](double length) { return static_cast<int64_t>(std::floor(by * length / static_cast<double>(step))) * step; };
        Size          out{ side(w), side(h) };
        if (out.width == 0 && out.height == 0) throw Error("the image is too small");
        if (out.height == 0) out = { std::min(image.width / image.height * step, most_ * step), step };
        else if (out.width == 0) out = { step, std::min(image.height / image.width * step, most_ * step) };
        return out;
    }

    int64_t patch_, pool_, most_;
};

class Gemma4Processor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const int64_t *   counts = numbers_of(values, "num_soft_tokens");
        const std::string image = token("image_token", "<|image|>"), begin = token("boi_token", "<|image>"), end = token("eoi_token", "<image|>");
        replace_each(prompt.text, image, images.size(), [&](size_t i) { return begin + repeat(image, counts[i]) + end; });
    }

    void add_audios(const std::vector<Audio> & audios, Prompt & prompt, ValueMap & values) const override {
        values.merge(audio_batch(feature_extractor(), audios));
        const Tensor      mask  = values.at("input_features_mask")->to_cpu();
        const std::string audio = token("audio_token", "<|audio|>"), begin = token("boa_token", "<|audio>"), end = token("eoa_token", "<audio|>");
        replace_each(prompt.text, audio, audios.size(), [&](size_t i) {
            // The encoder makes one of each 4 frames.
            const auto frames = static_cast<size_t>(mask.shape()[1]);
            int64_t    count  = 0;
            for (size_t f = 0; f < frames; f += 4) count += mask.as<uint8_t>()[i * frames + f];
            return begin + repeat(audio, count) + end;
        });
    }
};

} // namespace

TFCPP_REGISTER(gemma4_processor) {
    registry.add_image_processor("Gemma4ImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Gemma4ImageProcessor>(c); });
    registry.add_processor("Gemma4Processor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Gemma4Processor>(c, std::move(parts)); });
}

} // namespace transformers
