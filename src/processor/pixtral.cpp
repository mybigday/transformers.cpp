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

// Images that keep their proportions, with sides that are multiples of what becomes one token. Those of different sizes
// have zeros on the right and at the bottom; image_sizes [images, 2] are the heights and widths.
class PixtralImageProcessor final : public StandardImageProcessor {
public:
    explicit PixtralImageProcessor(nlohmann::json json) : StandardImageProcessor(std::move(json)) {
        const auto * patch = find_object(config(), "patch_size");
        const auto   side  = patch ? find_integer(*patch, { "height" }) : find_integer(config(), { "patch_size" });
        multiple_          = side.value_or(16) * find_integer(config(), { "spatial_merge_size" }).value_or(1);
        const auto * size  = find_object(config(), "size");
        longest_           = size ? find_integer(*size, { "longest_edge" }).value_or(1024) : 1024;
        if (multiple_ < 1 || longest_ < 1) throw Error("invalid configuration of PixtralImageProcessor");
        if (!config().contains("resample")) filter_ = math::Filter::bicubic;
        pads_ = true;
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        ValueMap             out = StandardImageProcessor::operator()(images);
        std::vector<int64_t> sizes;
        for (const auto & image : images) {
            const Size size = filter_ ? *target_size(size_of(image)) : size_of(image);
            sizes.insert(sizes.end(), { size.height, size.width });
        }
        out["image_sizes"] = numbers({ static_cast<int64_t>(images.size()), 2 }, sizes);
        return out;
    }

private:
    std::optional<Size> target_size(Size image) const override {
        const double ratio = std::max(static_cast<double>(image.height) / static_cast<double>(longest_), static_cast<double>(image.width) / static_cast<double>(longest_));
        const auto   side  = [&](int64_t length) {
            if (ratio > 1) length = static_cast<int64_t>(std::floor(static_cast<double>(length) / ratio));
            return std::max<int64_t>(1, (length + multiple_ - 1) / multiple_) * multiple_;
        };
        return Size{ side(image.width), side(image.height) };
    }

    int64_t multiple_, longest_;
};

// A token for each part of the image, and with `breaks` one after each row
class PixtralProcessor final : public MultimodalProcessor {
public:
    PixtralProcessor(nlohmann::json config, Components parts, bool breaks) : MultimodalProcessor(std::move(config), std::move(parts)), breaks_(breaks) {}

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const int64_t *   sizes = numbers_of(values, "image_sizes");
        const int64_t     side  = integer({ "patch_size" }, breaks_ ? 16 : 14) * integer({ "spatial_merge_size" }, breaks_ ? 1 : 2);
        const std::string image = token("image_token", "[IMG]"), next = token("image_break_token", "[IMG_BREAK]"), end = token("image_end_token", "[IMG_END]");
        replace_each(prompt.text, image, images.size(), [&](size_t i) {
            const int64_t     rows = sizes[2 * i] / side, columns = sizes[2 * i + 1] / side;
            const std::string row  = repeat(image, columns);
            return breaks_ ? repeat(row + next, rows - 1) + row + end : repeat(row, rows);
        });
    }

    bool breaks_;
};

} // namespace

TFCPP_REGISTER(pixtral_processor) {
    registry.add_image_processor("PixtralImageProcessor", [](const nlohmann::json & c) { return std::make_shared<PixtralImageProcessor>(c); });
    registry.add_processor("PixtralProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<PixtralProcessor>(c, std::move(parts), true); });
    registry.add_processor("LightOnOcrProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<PixtralProcessor>(c, std::move(parts), false); });
}

} // namespace transformers
