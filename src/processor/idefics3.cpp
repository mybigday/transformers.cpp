#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "processor/standard_image.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <cmath>

// Idefics3 and SmolVLM: a large image becomes tiles, with all of it in small as the last one.
namespace transformers {

namespace {

int64_t up_to(int64_t length, int64_t multiple) { return (length + multiple - 1) / multiple * multiple; }

int64_t longest_edge(const nlohmann::json & config, const char * key, int64_t fallback) {
    const auto * size = find_object(config, key);
    return size ? find_integer(*size, { "longest_edge" }).value_or(fallback) : fallback;
}

// pixel_values [1, tiles of all images, 3, height, width], pixel_attention_mask for them, and how many rows and columns of
// tiles each image has: 0 when it is not divided.
class Idefics3ImageProcessor final : public StandardImageProcessor {
public:
    explicit Idefics3ImageProcessor(nlohmann::json json) : StandardImageProcessor(std::move(json)) {
        tile_    = longest_edge(config(), "max_image_size", 364);
        longest_ = longest_edge(config(), "size", 4 * tile_);
        split_   = bool_or(config(), "do_image_splitting", true);
        if (tile_ < 1 || longest_ < 1) throw Error("invalid sizes in the config of Idefics3ImageProcessor");
        if (!config().contains("resample")) filter_ = math::Filter::lanczos;
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        if (images.empty()) throw Error("the image processor got no image");
        const Size           square{ tile_, tile_ };
        std::vector<Image>   tiles;
        std::vector<int64_t> rows, columns;
        for (const auto & image : images) {
            check(image);
            Image rgb = to_rgb(image);
            if (filter_) rgb = resize(rgb, target(size_of(rgb)), *filter_);
            const auto filter = filter_.value_or(math::Filter::lanczos);
            if (!split_) {
                rows.push_back(0);
                columns.push_back(0);
                tiles.push_back(resize(rgb, square, filter));
                continue;
            }
            // Sides that are multiples of a tile
            const double ratio = static_cast<double>(rgb.width) / rgb.height;
            Size         size;
            if (rgb.width >= rgb.height) {
                size.width  = up_to(rgb.width, tile_);
                size.height = up_to(static_cast<int64_t>(static_cast<double>(size.width) / ratio), tile_);
            } else {
                size.height = up_to(rgb.height, tile_);
                size.width  = up_to(static_cast<int64_t>(static_cast<double>(size.height) * ratio), tile_);
            }
            rgb               = resize(rgb, size, filter);
            const bool  large = size.width > tile_ || size.height > tile_;
            rows.push_back(large ? size.height / tile_ : 0);
            columns.push_back(large ? size.width / tile_ : 0);
            for (int64_t r = 0; r < rows.back(); ++r) {
                for (int64_t c = 0; c < columns.back(); ++c) tiles.push_back(crop(rgb, c * tile_, r * tile_, square));
            }
            tiles.push_back(resize(rgb, square, filter));
        }

        const auto   count = static_cast<int64_t>(tiles.size()), images_count = static_cast<int64_t>(images.size());
        const auto   side = static_cast<size_t>(tile_), plane = side * side;
        const Table  numbers_ = table();
        Tensor       pixels   = Tensor::uninitialized(DType::f32, { 1, count, 3, tile_, tile_ });
        for (size_t i = 0; i < tiles.size(); ++i) write_planes(tiles[i], numbers_, pixels.as<float>() + i * 3 * plane, side, plane);
        Tensor mask(DType::boolean, { 1, count, tile_, tile_ });
        std::fill_n(mask.as<uint8_t>(), mask.count(), uint8_t(1));
        return { { "pixel_values", make_value(std::move(pixels)) }, { "pixel_attention_mask", make_value(std::move(mask)) }, { "rows", numbers({ images_count }, rows) }, { "cols", numbers({ images_count }, columns) } };
    }

private:
    // The longer side as wanted, and the other one even
    Size target(Size image) const {
        const double      ratio = static_cast<double>(image.width) / static_cast<double>(image.height);
        constexpr int64_t kMost = 4096;
        Size              out;
        const auto        even = [](double x) { return static_cast<int64_t>(x) + static_cast<int64_t>(x) % 2; };
        if (image.width >= image.height) out = { longest_, even(static_cast<double>(longest_) / ratio) };
        else out = { even(static_cast<double>(longest_) * ratio), longest_ };
        out                = { std::max<int64_t>(out.width, 1), std::max<int64_t>(out.height, 1) };
        const double again = static_cast<double>(out.width) / static_cast<double>(out.height);
        if (out.width >= out.height && out.width > kMost) out = { kMost, static_cast<int64_t>(kMost / again) };
        else if (out.height > out.width && out.height > kMost) out = { static_cast<int64_t>(kMost * again), kMost };
        return { std::max<int64_t>(out.width, 1), std::max<int64_t>(out.height, 1) };
    }

    int64_t tile_, longest_;
    bool    split_;
};

class Idefics3Processor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const int64_t *   rows = numbers_of(values, "rows"), *columns = numbers_of(values, "cols");
        const std::string image = token("image_token", "<image>"), fake = "<fake_token_around_image>";
        const std::string tokens = repeat(image, integer({ "image_seq_len" }, 169)), whole = fake + "<global-img>" + tokens + fake;
        replace_each(prompt.text, image, images.size(), [&](size_t i) {
            std::string out;
            for (int64_t r = 1; r <= rows[i]; ++r) {
                for (int64_t c = 1; c <= columns[i]; ++c) out += fake + "<row_" + std::to_string(r) + "_col_" + std::to_string(c) + ">" + tokens;
                out += '\n';
            }
            return out.empty() ? whole : out + '\n' + whole;
        });
    }
};

} // namespace

TFCPP_REGISTER(idefics3_processor) {
    for (const char * name : { "Idefics3", "SmolVLM" }) {
        registry.add_image_processor(std::string(name) + "ImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Idefics3ImageProcessor>(c); });
        registry.add_processor(std::string(name) + "Processor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Idefics3Processor>(c, std::move(parts)); });
    }
}

} // namespace transformers
