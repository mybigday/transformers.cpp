#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "processor/standard_image.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <cmath>

// Qwen2-VL, and the models that see images as it does: later ones of Qwen, GLM and LFM3-VL
namespace transformers {

namespace {

// Patches of images that keep their size as far as possible: pixel_values [patches of all images, numbers of a patch],
// and image_grid_thw [images, 3], which are the patches in time, down and across.
class Qwen2VLImageProcessor final : public StandardImageProcessor {
public:
    // The limits count the pixels of `frames` equal images.
    explicit Qwen2VLImageProcessor(nlohmann::json json, bool counts_frames = false) : StandardImageProcessor(std::move(json)) {
        const auto * size = find_object(config(), "size");
        patch_            = find_integer(config(), { "patch_size" }).value_or(14);
        merge_            = find_integer(config(), { "merge_size" }).value_or(2);
        frames_           = find_integer(config(), { "temporal_patch_size" }).value_or(2);
        least_            = size ? find_integer(*size, { "shortest_edge" }) : std::nullopt;
        most_             = size ? find_integer(*size, { "longest_edge" }) : std::nullopt;
        if (const auto n = find_integer(config(), { "min_pixels" })) least_ = n;
        if (const auto n = find_integer(config(), { "max_pixels" })) most_ = n;
        if (!least_) least_ = counts_frames ? 112 * 112 : 56 * 56;
        if (!most_) most_ = 28 * 28 * (counts_frames ? 15000 : 1280);
        if (patch_ < 1 || merge_ < 1 || frames_ < 1 || *least_ < 1 || *most_ < 1) throw Error("invalid configuration of Qwen2VLImageProcessor");
        if (counts_frames) counted_ = frames_;
        if (!config().contains("resample")) filter_ = math::Filter::bicubic;
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        if (images.empty()) throw Error("the image processor got no image");
        std::vector<Image>   ready;
        std::vector<int64_t> grids;
        int64_t              patches = 0;
        for (const auto & image : images) {
            check(image);
            Image rgb = to_rgb(image);
            if (filter_) rgb = resize(rgb, smart_size(size_of(rgb)), *filter_);
            if (rgb.width % (patch_ * merge_) || rgb.height % (patch_ * merge_)) throw Error("the image does not consist of whole patches");
            grids.insert(grids.end(), { 1, rgb.height / patch_, rgb.width / patch_ });
            patches += rgb.height / patch_ * (rgb.width / patch_);
            ready.push_back(std::move(rgb));
        }
        const auto   side = static_cast<size_t>(patch_), merge = static_cast<size_t>(merge_), plane = side * side, frames = static_cast<size_t>(frames_), size = 3 * frames * plane;
        const Table  colours = table();
        Tensor       pixels  = Tensor::uninitialized(DType::f32, { patches, static_cast<int64_t>(size) });
        std::vector<float> patch(3 * plane);
        float *            to = pixels.as<float>();
        for (const auto & image : ready) {
            // Those that the model will merge to one token follow each other.
            const size_t across = static_cast<size_t>(image.width) / side, down = static_cast<size_t>(image.height) / side;
            for (size_t i = 0; i < across * down; ++i, to += size) {
                const size_t block = i / (merge * merge), inner = i % (merge * merge), blocks = across / merge;
                const size_t x = block % blocks * merge + inner % merge, y = block / blocks * merge + inner / merge;
                write_patch(image, colours, x * side, y * side, side, true, patch.data());
                for (size_t c = 0; c < 3; ++c) { // each frame is the same image
                    for (size_t t = 0; t < frames; ++t) std::copy_n(patch.data() + c * plane, plane, to + (c * frames + t) * plane);
                }
            }
        }
        return { { "pixel_values", make_value(std::move(pixels)) }, { "image_grid_thw", numbers({ static_cast<int64_t>(images.size()), 3 }, grids) } };
    }

    int64_t merged() const { return merge_ * merge_; }

private:
    Size smart_size(Size image) const {
        const auto [low, high] = std::minmax(image.width, image.height);
        if (high > 200 * low) throw Error("the image is more than 200 times as long as it is wide");
        const int64_t factor = patch_ * merge_;
        const double  w = static_cast<double>(image.width), h = static_cast<double>(image.height), f = static_cast<double>(factor), all = w * h * static_cast<double>(counted_);
        const auto    round = [&](double length) { return static_cast<int64_t>(std::nearbyint(length / f)) * factor; };
        Size          out{ round(w), round(h) };
        if (counted_ * out.width * out.height > *most_) {
            const double by   = std::sqrt(all / static_cast<double>(*most_));
            const auto   side = [&](double length) { return std::max(factor, static_cast<int64_t>(std::floor(length / by / f)) * factor); };
            out               = { side(w), side(h) };
        } else if (counted_ * out.width * out.height < *least_) {
            const double by   = std::sqrt(static_cast<double>(*least_) / all);
            const auto   side = [&](double length) { return static_cast<int64_t>(std::ceil(length * by / f)) * factor; };
            out               = { side(w), side(h) };
        }
        return { std::max(out.width, factor), std::max(out.height, factor) };
    }

    int64_t                patch_, merge_, frames_, counted_ = 1;
    std::optional<int64_t> least_, most_;
};

class Qwen2VLProcessor final : public MultimodalProcessor {
public:
    Qwen2VLProcessor(nlohmann::json config, Components parts, const char * image) : MultimodalProcessor(std::move(config), std::move(parts)), image_(image) {}

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        const auto * processor = dynamic_cast<const Qwen2VLImageProcessor *>(&image_processor());
        if (!processor) throw Error("the processor of the model needs the image processor of Qwen2-VL");
        values.merge((*processor)(images));
        const int64_t *   grid  = numbers_of(values, "image_grid_thw");
        const std::string image = token("image_token", image_);
        replace_each(prompt.text, image, images.size(), [&](size_t i) { return repeat(image, grid[3 * i] * grid[3 * i + 1] * grid[3 * i + 2] / processor->merged()); });
    }

    const char * image_;
};

} // namespace

TFCPP_REGISTER(qwen2_vl_processor) {
    for (const char * name : { "Qwen2VL", "Qwen2_5_VL", "Qwen3VL", "Lfm3Vl" }) {
        registry.add_image_processor(std::string(name) + "ImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Qwen2VLImageProcessor>(c); });
    }
    for (const char * name : { "Glm4v", "Glm46V", "GlmOcr" }) {
        registry.add_image_processor(std::string(name) + "ImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Qwen2VLImageProcessor>(c, true); });
    }
    const auto add = [&](const char * name, const char * image) {
        registry.add_processor(name, [image](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Qwen2VLProcessor>(c, std::move(parts), image); });
    };
    for (const char * name : { "Qwen2VLProcessor", "Qwen2_5_VLProcessor", "Qwen3VLProcessor" }) add(name, "<|image_pad|>");
    for (const char * name : { "Glm4vProcessor", "Glm46VProcessor", "GlmOcrProcessor", "Lfm3VlProcessor" }) add(name, "<|image|>");
}

} // namespace transformers
