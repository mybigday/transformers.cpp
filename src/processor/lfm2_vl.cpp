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

// Patches of images that keep their proportions; a large image becomes tiles, with all of it in small as the last one.
// pixel_values [tiles, patches, numbers of a patch] with pixel_attention_mask and spatial_shapes, which are the rows and
// columns of patches. Also image_rows and image_cols of tiles, and image_sizes, which is that of the whole image.
class Lfm2VlImageProcessor final : public StandardImageProcessor {
public:
    explicit Lfm2VlImageProcessor(nlohmann::json json) : StandardImageProcessor(std::move(json)) {
        const auto number = [&](const char * key, int64_t fallback) {
            const int64_t n = find_integer(config(), { key }).value_or(fallback);
            if (n < 1) throw Error(std::string("invalid '") + key + "' in the config of Lfm2VlImageProcessor");
            return n;
        };
        patch_       = number("encoder_patch_size", 16);
        factor_      = patch_ * number("downsample_factor", 2);
        tile_        = number("tile_size", 512);
        least_       = number("min_image_tokens", 64) * factor_ * factor_;
        most_        = number("max_image_tokens", 256) * factor_ * factor_;
        min_tiles_   = number("min_tiles", 2);
        max_tiles_   = number("max_tiles", 10);
        split_       = bool_or(config(), "do_image_splitting", true) && max_tiles_ > 1;
        thumbnail_   = bool_or(config(), "use_thumbnail", true);
        if (const auto it = config().find("max_pixels_tolerance"); it != config().end() && it->is_number()) tolerance_ = it->get<double>();
        if (min_tiles_ > max_tiles_) throw Error("invalid 'min_tiles' in the config of Lfm2VlImageProcessor");
        if (!filter_) filter_ = static_cast<math::Filter>(find_integer(config(), { "resample" }).value_or(2)); // whatever do_resize says
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        if (images.empty()) throw Error("the image processor got no image");
        std::vector<Image>   tiles;
        std::vector<int64_t> rows, columns, sizes, shapes;
        for (const auto & image : images) {
            check(image);
            const Image rgb = to_rgb(image);
            const Size  small = smart_size(size_of(rgb));
            const Size  grid  = split_ && too_large(size_of(rgb)) ? grid_for(size_of(rgb)) : Size{ 1, 1 };
            sizes.insert(sizes.end(), { small.height, small.width });
            rows.push_back(grid.height);
            columns.push_back(grid.width);
            const bool divided = grid != Size{ 1, 1 };
            if (divided) {
                const Image large = resize(rgb, { grid.width * tile_, grid.height * tile_ }, *filter_);
                for (int64_t r = 0; r < grid.height; ++r) {
                    for (int64_t c = 0; c < grid.width; ++c) tiles.push_back(crop(large, c * tile_, r * tile_, { tile_, tile_ }));
                }
            }
            if (!divided || thumbnail_) tiles.push_back(resize(rgb, small, *filter_));
        }

        const auto    count = static_cast<int64_t>(tiles.size());
        const int64_t patches = std::max(most_ / (patch_ * patch_), split_ ? (tile_ / patch_) * (tile_ / patch_) : 0);
        const auto    side    = static_cast<size_t>(patch_), size = side * side * 3, row = static_cast<size_t>(patches);
        const Table   colours = table();
        Tensor        pixels(DType::f32, { count, patches, static_cast<int64_t>(size) }), mask(DType::i64, { count, patches });
        for (size_t t = 0; t < tiles.size(); ++t) {
            const auto across = static_cast<size_t>(tiles[t].width) / side, down = static_cast<size_t>(tiles[t].height) / side;
            for (size_t i = 0; i < across * down; ++i) write_patch(tiles[t], colours, i % across * side, i / across * side, side, false, pixels.as<float>() + (t * row + i) * size);
            std::fill_n(mask.as<int64_t>() + t * row, across * down, 1);
            shapes.insert(shapes.end(), { static_cast<int64_t>(down), static_cast<int64_t>(across) });
        }
        const auto n = static_cast<int64_t>(images.size());
        return { { "pixel_values", make_value(std::move(pixels)) }, { "pixel_attention_mask", make_value(std::move(mask)) }, { "spatial_shapes", numbers({ count, 2 }, shapes) },
                 { "image_rows", numbers({ n }, rows) }, { "image_cols", numbers({ n }, columns) }, { "image_sizes", numbers({ n, 2 }, sizes) } };
    }

    // The tokens of an image, or part of one, of this size
    int64_t tokens(int64_t width, int64_t height) const {
        const int64_t by   = factor_ / patch_;
        const auto    side = [&](int64_t length) { return (length / patch_ + by - 1) / by; };
        return side(width) * side(height);
    }
    int64_t tile_tokens() const { return tokens(tile_, tile_); }
    bool    has_thumbnail() const { return thumbnail_; }

private:
    int64_t rounded(int64_t length) const { return static_cast<int64_t>(std::nearbyint(static_cast<double>(length) / static_cast<double>(factor_))) * factor_; }

    bool too_large(Size image) const {
        const int64_t w = std::max(patch_, rounded(image.width)), h = std::max(patch_, rounded(image.height));
        return static_cast<double>(w * h) > static_cast<double>(most_) * tolerance_;
    }

    Size smart_size(Size image) const {
        const double w = static_cast<double>(image.width), h = static_cast<double>(image.height), f = static_cast<double>(factor_);
        Size         out{ std::max(factor_, rounded(image.width)), std::max(factor_, rounded(image.height)) };
        if (out.width * out.height > most_) {
            const double by   = std::sqrt(w * h / static_cast<double>(most_));
            const auto   side = [&](double length) { return std::max(factor_, static_cast<int64_t>(std::floor(length / by / f)) * factor_); };
            out               = { side(w), side(h) };
        } else if (out.width * out.height < least_) {
            const double by   = std::sqrt(static_cast<double>(least_) / (w * h));
            const auto   side = [&](double length) { return static_cast<int64_t>(std::ceil(length * by / f)) * factor_; };
            out               = { side(w), side(h) };
        }
        return out;
    }

    // How many tiles there are across and down: as close to the proportions of the image as possible
    Size grid_for(Size image) const {
        const double ratio = static_cast<double>(image.width) / static_cast<double>(image.height), area = static_cast<double>(image.width) * static_cast<double>(image.height);
        double       least = INFINITY;
        Size         best{ 1, 1 };
        for (int64_t n = min_tiles_; n <= max_tiles_; ++n) {
            for (int64_t w = 1; w <= n; ++w) {
                if (n % w) continue;
                const double off = std::abs(ratio - static_cast<double>(w) / static_cast<double>(n / w));
                if (off < least || (off == least && area > 0.5 * static_cast<double>(tile_ * tile_ * n))) best = { w, n / w };
                least = std::min(least, off);
            }
        }
        return best;
    }

    int64_t patch_, factor_, tile_, least_, most_, min_tiles_, max_tiles_;
    bool    split_, thumbnail_;
    double  tolerance_ = 2;
};

class Lfm2VlProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        const auto * processor = dynamic_cast<const Lfm2VlImageProcessor *>(&image_processor());
        if (!processor) throw Error("Lfm2VlProcessor needs the image processor of its model");
        values.merge((*processor)(images));
        const int64_t *   rows = numbers_of(values, "image_rows"), *columns = numbers_of(values, "image_cols"), *sizes = numbers_of(values, "image_sizes");
        const std::string image = token("image_token", "<image>"), begin = token("image_start_token", "<|image_start|>"), end = token("image_end_token", "<|image_end|>");
        const std::string small = token("image_thumbnail", "<|img_thumbnail|>"), tile = repeat(image, processor->tile_tokens());
        replace_each(prompt.text, image, images.size(), [&](size_t i) {
            const std::string whole = repeat(image, processor->tokens(sizes[2 * i + 1], sizes[2 * i]));
            if (rows[i] * columns[i] == 1) return begin + whole + end;
            std::string out = begin;
            for (int64_t r = 1; r <= rows[i]; ++r) {
                for (int64_t c = 1; c <= columns[i]; ++c) out += "<|img_row_" + std::to_string(r) + "_col_" + std::to_string(c) + "|>" + tile;
            }
            return out + (processor->has_thumbnail() ? small + whole : "") + end;
        });
    }
};

} // namespace

TFCPP_REGISTER(lfm2_vl_processor) {
    registry.add_image_processor("Lfm2VlImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Lfm2VlImageProcessor>(c); });
    registry.add_processor("Lfm2VlProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Lfm2VlProcessor>(c, std::move(parts)); });
}

} // namespace transformers
