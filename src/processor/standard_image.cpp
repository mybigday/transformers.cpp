#include "processor/standard_image.h"

#include "core/register.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace {

using Json = nlohmann::json;

// {"height": 224, "width": 224}, or a number for both
std::optional<Size> both_sides(const Json & config, const char * key) {
    const auto it = config.find(key);
    if (it == config.end()) return std::nullopt;
    if (it->is_number_integer()) return Size{ it->get<int64_t>(), it->get<int64_t>() };
    if (it->is_array() && it->size() == 2) return Size{ it->at(1).get<int64_t>(), it->at(0).get<int64_t>() };
    if (!it->is_object()) return std::nullopt;
    const auto width = find_integer(*it, { "width", "shortest_edge" }), height = find_integer(*it, { "height", "shortest_edge" });
    return width && height ? std::optional<Size>({ *width, *height }) : std::nullopt;
}

int64_t scaled(double by, int64_t side, int64_t of) { return static_cast<int64_t>(by * static_cast<double>(side) / static_cast<double>(of)); }

} // namespace

Size with_shorter_side(Size image, int64_t shorter) {
    const auto s = static_cast<double>(shorter);
    return image.width <= image.height ? Size{ shorter, scaled(s, image.height, image.width) } : Size{ scaled(s, image.width, image.height), shorter };
}

StandardImageProcessor::StandardImageProcessor(Json json) : ImageProcessor(std::move(json)) {
    const Json & c     = config();
    const auto   three = [&](std::initializer_list<const char *> keys, std::array<float, 4> & out) {
        for (const char * key : keys) {
            const auto it = c.find(key);
            if (it == c.end() || it->is_null()) continue;
            if (it->is_number()) out.fill(it->get<float>());
            else if (it->is_array() && it->size() <= 4) std::transform(it->begin(), it->end(), out.begin(), [](const Json & x) { return x.get<float>(); });
            else throw Error(std::string("bad '") + key + "' in the config of the image processor");
            return true;
        }
        return false;
    };
    const bool has_mean = three({ "image_mean", "mean" }, mean_);
    three({ "image_std", "std" }, std_);
    if (!bool_or(c, "do_normalize", has_mean)) {
        mean_ = {};
        std_  = { 1, 1, 1, 1 };
    }
    if (!bool_or(c, "do_rescale", true)) scale_ = 1;
    else if (const auto it = c.find("rescale_factor"); it != c.end() && it->is_number()) scale_ = it->get<double>();
    bgr_ = bool_or(c, "do_flip_channel_order", false);

    const auto number = find_integer(c, { "resample" }).value_or(2);
    if (number < 0 || number > 5) throw Error("unknown 'resample' in the config of the image processor");
    if (bool_or(c, "do_resize", true)) filter_ = static_cast<math::Filter>(number);
}

std::optional<Size> StandardImageProcessor::target_size(Size image) const {
    const auto it = config().find("size");
    if (it == config().end() || it->is_null()) return std::nullopt;
    if (it->is_number_integer() && !square_) return with_shorter_side(image, it->get<int64_t>());
    if (it->is_object()) {
        const auto shorter = find_integer(*it, { "shortest_edge" }), longer = find_integer(*it, { "longest_edge" });
        if (longer) {
            // The shorter side is as wanted, unless the other one becomes too long.
            const auto [low, high] = std::minmax(image.width, image.height);
            const double limit     = static_cast<double>(*longer);
            if (!shorter || scaled(static_cast<double>(*shorter), high, low) > *longer) {
                const double by = limit / static_cast<double>(high);
                return Size{ static_cast<int64_t>(static_cast<double>(image.width) * by), static_cast<int64_t>(static_cast<double>(image.height) * by) };
            }
        }
        if (shorter) return with_shorter_side(image, *shorter);
    }
    const auto both = both_sides(config(), "size");
    if (!both) throw Error("unknown 'size' in the config of the image processor: " + it->dump());
    return both;
}

Image StandardImageProcessor::prepare(const Image & rgb) const {
    Image out = rgb;
    if (filter_) {
        if (const auto size = target_size(size_of(out))) out = resize(out, *size, *filter_);
    }
    if (bool_or(config(), "do_center_crop", false)) {
        const auto size = both_sides(config(), "crop_size");
        if (!size) throw Error("the config of the image processor has no 'crop_size'");
        out = center_crop(out, *size);
    }
    return out;
}

StandardImageProcessor::Numbers StandardImageProcessor::rescaled() const {
    Numbers out;
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(static_cast<double>(i) * scale_) + offset_;
    return out;
}

float StandardImageProcessor::normalized(float x, size_t channel) const {
    x = (x - mean_[channel]) / std_[channel];
    for (int i = 1; i < divide_; ++i) x /= std_[channel];
    return x;
}

StandardImageProcessor::Table StandardImageProcessor::table() const {
    Table out;
    out.fill(rescaled());
    for (size_t c = 0; c < 3; ++c) {
        for (float & x : out[c]) x = normalized(x, c);
    }
    return out;
}

void StandardImageProcessor::write_planes(const Image & rgb, const Table & table, float * out, size_t width, size_t plane) const {
    const auto w = static_cast<size_t>(rgb.width), h = static_cast<size_t>(rgb.height);
    for (size_t y = 0; y < h; ++y) {
        const uint8_t * from = rgb.pixels.data() + y * w * 3;
        for (size_t c = 0; c < 3; ++c) {
            float * to = out + (bgr_ ? 2 - c : c) * plane + y * width;
            for (size_t x = 0; x < w; ++x) to[x] = table[c][from[x * 3 + c]];
        }
    }
}

void write_patch(const Image & rgb, const std::array<std::array<float, 256>, 3> & table, size_t x, size_t y, size_t side, bool channels_first, float * out) {
    const size_t pixel = channels_first ? 1 : 3, channel = channels_first ? side * side : 1;
    for (size_t row = 0; row < side; ++row) {
        const uint8_t * from = rgb.pixels.data() + ((y + row) * static_cast<size_t>(rgb.width) + x) * 3;
        for (size_t c = 0; c < 3; ++c) {
            float * to = out + row * side * pixel + c * channel;
            for (size_t i = 0; i < side; ++i) to[i * pixel] = table[c][from[i * 3 + c]];
        }
    }
}

ValueMap StandardImageProcessor::operator()(const std::vector<Image> & images) const {
    if (images.empty()) throw Error("the image processor got no image");
    std::vector<Image> ready;
    Size               size;
    for (const auto & image : images) {
        check(image);
        ready.push_back(prepare(to_rgb(image)));
        const Size now = size_of(ready.back());
        if (!pads_ && ready.size() > 1 && now != size) throw Error("the image processor makes images of different sizes, which cannot be one batch");
        size = { std::max(size.width, now.width), std::max(size.height, now.height) };
    }
    size = padded_size(size);

    const auto     count = static_cast<int64_t>(images.size());
    const auto     width = static_cast<size_t>(size.width), plane = width * static_cast<size_t>(size.height);
    const bool     full  = std::all_of(ready.begin(), ready.end(), [&](const Image & i) { return size_of(i) == size; });
    const Shape    shape{ count, 3, size.height, size.width };
    Tensor         out = full ? Tensor::uninitialized(DType::f32, shape) : Tensor(DType::f32, shape);
    Tensor         mask;
    if (masks_) mask = Tensor(DType::i64, { count, size.height, size.width });
    const Table numbers = table();
    for (size_t i = 0; i < ready.size(); ++i) {
        write_planes(ready[i], numbers, out.as<float>() + i * 3 * plane, width, plane);
        for (size_t y = 0; masks_ && y < static_cast<size_t>(ready[i].height); ++y) std::fill_n(mask.as<int64_t>() + i * plane + y * width, ready[i].width, 1);
    }
    ValueMap values{ { "pixel_values", make_value(out) } };
    if (masks_) values["pixel_mask"] = make_value(mask);
    return values;
}

namespace {

// Where a size that is only one number is that of the shorter side.
class ShorterSide final : public StandardImageProcessor {
public:
    explicit ShorterSide(Json config) : StandardImageProcessor(std::move(config)) { square_ = false; }
};

class EfficientNet final : public StandardImageProcessor {
public:
    explicit EfficientNet(Json json) : StandardImageProcessor(std::move(json)) {
        if (bool_or(config(), "rescale_offset", false)) offset_ = -1;
        if (bool_or(config(), "include_top", true)) divide_ = 2;
    }
};

class Levit final : public StandardImageProcessor {
public:
    explicit Levit(Json config) : StandardImageProcessor(std::move(config)) { square_ = false; }

private:
    std::optional<Size> target_size(Size image) const override {
        const auto * size    = find_object(config(), "size");
        const auto   shorter = size ? find_integer(*size, { "shortest_edge" }) : find_integer(config(), { "size" });
        return shorter ? with_shorter_side(image, static_cast<int64_t>(256.0 / 224 * static_cast<double>(*shorter))) : StandardImageProcessor::target_size(image);
    }
};

class ConvNext final : public StandardImageProcessor {
public:
    using StandardImageProcessor::StandardImageProcessor;

private:
    Image prepare(const Image & rgb) const override {
        const auto * size    = find_object(config(), "size");
        const auto   shorter = size ? find_integer(*size, { "shortest_edge" }) : find_integer(config(), { "size" });
        if (!filter_) return rgb;
        if (!shorter) throw Error("the config of the image processor has no 'shortest_edge'");
        if (*shorter >= 384) return resize(rgb, { *shorter, *shorter }, *filter_);
        const auto   it   = config().find("crop_pct");
        const double part = it != config().end() && it->is_number() ? it->get<double>() : 224.0 / 256;
        return center_crop(resize(rgb, with_shorter_side(size_of(rgb), static_cast<int64_t>(static_cast<double>(*shorter) / part)), *filter_), { *shorter, *shorter });
    }
};

class DPT final : public StandardImageProcessor {
public:
    using StandardImageProcessor::StandardImageProcessor;

private:
    std::optional<Size> target_size(Size image) const override {
        const auto size = both_sides(config(), "size");
        if (!size) throw Error("the config of the image processor has no 'height' and 'width'");
        double x = static_cast<double>(size->width) / static_cast<double>(image.width), y = static_cast<double>(size->height) / static_cast<double>(image.height);
        if (bool_or(config(), "keep_aspect_ratio", false)) (std::abs(1 - x) < std::abs(1 - y) ? y : x) = std::abs(1 - x) < std::abs(1 - y) ? x : y;
        const auto multiple = static_cast<double>(std::max<int64_t>(1, find_integer(config(), { "ensure_multiple_of" }).value_or(1)));
        const auto side     = [&](double by, int64_t length) { return static_cast<int64_t>(std::nearbyint(by * static_cast<double>(length) / multiple) * multiple); };
        return Size{ side(x, image.width), side(y, image.height) };
    }
};

class GLPN final : public StandardImageProcessor {
public:
    using StandardImageProcessor::StandardImageProcessor;

private:
    std::optional<Size> target_size(Size image) const override {
        const int64_t by = find_integer(config(), { "size_divisor" }).value_or(32);
        return Size{ image.width / by * by, image.height / by * by };
    }
};

// DETR, and what came after it. `multiple` is that of the sides, rounded down.
class Detr : public StandardImageProcessor {
public:
    explicit Detr(Json config, int64_t multiple = 1) : StandardImageProcessor(std::move(config)), multiple_(multiple) { pads_ = masks_ = true; }

private:
    std::optional<Size> target_size(Size image) const override {
        const auto & size   = config().contains("size") ? config()["size"] : config();
        const auto   number = [&](const char * key) { return size.is_object() ? find_integer(size, { key }) : std::nullopt; };
        auto         shorter = number("shortest_edge"), longer = number("longest_edge");
        if (size.is_number_integer()) shorter = size.get<int64_t>();
        if (!longer) longer = find_integer(config(), { "max_size" });
        if (const auto w = number("max_width"), h = number("max_height"); w && h) {
            const double by = std::min(static_cast<double>(*h) / static_cast<double>(image.height), static_cast<double>(*w) / static_cast<double>(image.width));
            return Size{ static_cast<int64_t>(static_cast<double>(image.width) * by), static_cast<int64_t>(static_cast<double>(image.height) * by) };
        }
        if (!shorter) return StandardImageProcessor::target_size(image);

        const auto [low, high] = std::minmax(image.width, image.height);
        double side            = static_cast<double>(*shorter);
        if (longer && static_cast<double>(high) / static_cast<double>(low) * side > static_cast<double>(*longer)) {
            side    = static_cast<double>(*longer) * static_cast<double>(low) / static_cast<double>(high);
            shorter = static_cast<int64_t>(std::nearbyint(side));
        }
        Size out = image;
        if (low != *shorter) out = image.width < image.height ? Size{ *shorter, scaled(side, image.height, image.width) } : Size{ scaled(side, image.width, image.height), *shorter };
        return Size{ out.width / multiple_ * multiple_, out.height / multiple_ * multiple_ };
    }

    int64_t multiple_;
};

class Yolos final : public Detr {
public:
    explicit Yolos(Json config) : Detr(std::move(config), 16) {}
};

class MaskFormer final : public StandardImageProcessor {
public:
    explicit MaskFormer(Json config) : StandardImageProcessor(std::move(config)) {
        square_ = false;
        pads_ = masks_ = true;
    }

private:
    std::optional<Size> target_size(Size image) const override {
        const auto    size   = StandardImageProcessor::target_size(image);
        const int64_t by     = std::max<int64_t>(1, find_integer(config(), { "size_divisor", "size_divisibility" }).value_or(32));
        const auto    longer = find_integer(config(), { "max_size" });
        if (!size) return size;
        Size out = *size;
        if (const int64_t high = std::max(out.width, out.height); longer && high > *longer) {
            const auto shorter = static_cast<double>(*longer) * static_cast<double>(std::min(out.width, out.height)) / static_cast<double>(high);
            out                = out.width <= out.height ? Size{ static_cast<int64_t>(shorter), *longer } : Size{ *longer, static_cast<int64_t>(shorter) };
        }
        return Size{ (out.width + by - 1) / by * by, (out.height + by - 1) / by * by };
    }
};

// For pages of documents. They become as large as fits, with a border.
class Donut : public StandardImageProcessor {
public:
    using StandardImageProcessor::StandardImageProcessor;

protected:
    Image prepare(const Image & rgb) const override {
        auto size = both_sides(config(), "size");
        if (!size) throw Error("the config of the image processor has no 'height' and 'width'");
        if (config()["size"].is_array()) std::swap(size->width, size->height); // the old configs have the width first
        Image out = rgb;
        if (bool_or(config(), "do_align_long_axis", bool_or(config(), "do_align_axis", false)) && (out.width > out.height) != (size->width > size->height) && out.width != out.height && size->width != size->height) out = rotate_right(out);
        if (filter_) out = resize(out, with_shorter_side(size_of(out), std::min(size->width, size->height)), *filter_);
        if (bool_or(config(), "do_thumbnail", true)) {
            Size to{ std::min<int64_t>(out.width, size->width), std::min<int64_t>(out.height, size->height) };
            if (to != size_of(out)) {
                if (out.height > out.width) to.width = out.width * to.height / out.height;
                else if (out.width > out.height) to.height = out.height * to.width / out.width;
                out = resize(out, to, math::Filter::bicubic); // whatever the config says
            }
        }
        if (bool_or(config(), "do_pad", true)) out = crop(out, -((size->width - out.width) / 2), -((size->height - out.height) / 2), *size);
        return out;
    }
};

class Nougat final : public Donut {
public:
    using Donut::Donut;

private:
    Image prepare(const Image & rgb) const override { return Donut::prepare(bool_or(config(), "do_crop_margin", true) ? without_margin(rgb) : rgb); }

    static Image without_margin(const Image & rgb) {
        const Image grey      = to_grey(rgb);
        const auto [low, high] = std::minmax_element(grey.pixels.begin(), grey.pixels.end());
        if (*low == *high) return rgb;
        const int from = *low, range = *high - *low;
        int       left = grey.width, top = grey.height, right = -1, bottom = -1;
        for (int y = 0; y < grey.height; ++y) {
            for (int x = 0; x < grey.width; ++x) {
                const int value = grey.pixels[static_cast<size_t>(y) * static_cast<size_t>(grey.width) + static_cast<size_t>(x)];
                if ((value - from) * 255 >= 200 * range) continue;
                left   = std::min(left, x);
                right  = std::max(right, x);
                top    = std::min(top, y);
                bottom = y;
            }
        }
        return crop(rgb, left, top, { right - left + 1, bottom - top + 1 });
    }
};

// Adds a border on the right and at the bottom, in which the image is mirrored.
class Swin2SR final : public StandardImageProcessor {
public:
    explicit Swin2SR(Json config) : StandardImageProcessor(std::move(config)) { filter_.reset(); }

private:
    Image prepare(const Image & rgb) const override {
        if (!bool_or(config(), "do_pad", true)) return rgb;
        const int64_t by  = find_integer(config(), { "size_divisor", "pad_size" }).value_or(8);
        Image         out = crop(rgb, 0, 0, { (rgb.width / by + 1) * by, (rgb.height / by + 1) * by });
        const auto    mirror = [](int at, int size) { return at % (2 * size) < size ? at % (2 * size) : 2 * size - 1 - at % (2 * size); };
        for (int y = 0; y < out.height; ++y) {
            for (int x = y < rgb.height ? rgb.width : 0; x < out.width; ++x) {
                const size_t from = (static_cast<size_t>(mirror(y, rgb.height)) * static_cast<size_t>(rgb.width) + static_cast<size_t>(mirror(x, rgb.width))) * 3;
                std::copy_n(rgb.pixels.data() + from, 3, out.pixels.data() + (static_cast<size_t>(y) * static_cast<size_t>(out.width) + static_cast<size_t>(x)) * 3);
            }
        }
        return out;
    }
};

// Makes the image a square by a grey border on the right or at the bottom, which its boxes are relative to.
class Owlv2 final : public StandardImageProcessor {
public:
    using StandardImageProcessor::StandardImageProcessor;

    ValueMap operator()(const std::vector<Image> & images) const override {
        const auto size = both_sides(config(), "size");
        if (!size) throw Error("the config of the image processor has no 'height' and 'width'");
        const auto         width = static_cast<size_t>(size->width), height = static_cast<size_t>(size->height), plane = width * height;
        const Numbers      numbers = rescaled();
        Tensor             out     = Tensor::uninitialized(DType::f32, { static_cast<int64_t>(images.size()), 3, size->height, size->width });
        std::vector<float> square;
        for (size_t i = 0; i < images.size(); ++i) {
            check(images[i]);
            const Image rgb = to_rgb(images[i]);
            const auto  w = static_cast<size_t>(rgb.width), h = static_cast<size_t>(rgb.height), side = std::max(w, h);
            for (size_t c = 0; c < 3; ++c) {
                square.assign(side * side, 0.5f);
                for (size_t y = 0; y < h; ++y) {
                    for (size_t x = 0; x < w; ++x) square[y * side + x] = numbers[rgb.pixels[(y * w + x) * 3 + c]];
                }
                float * to = out.as<float>() + (i * 3 + c) * plane;
                math::resize_smooth(square.data(), side, side, to, width, height);
                for (size_t k = 0; k < plane; ++k) to[k] = normalized(to[k], c);
            }
        }
        return { { "pixel_values", make_value(out) } };
    }

    std::pair<double, double> frame(const Image & image) const override {
        const double side = std::max(image.width, image.height);
        return { side, side };
    }
};

// What transformers.js makes of models that name no class of transformers, such as MODNet and RMBG
class ImageFeatureExtractor final : public StandardImageProcessor {
public:
    using StandardImageProcessor::StandardImageProcessor;

private:
    std::optional<Size> target_size(Size image) const override {
        auto          size = StandardImageProcessor::target_size(image);
        const int64_t by   = std::max<int64_t>(1, find_integer(config(), { "size_divisibility", "size_divisor" }).value_or(1));
        if (size) size = Size{ size->width / by * by, size->height / by * by };
        return size;
    }
};

// Its models read BGR, which old configs do not say.
class MobileViT final : public StandardImageProcessor {
public:
    explicit MobileViT(Json config) : StandardImageProcessor(std::move(config)) {
        square_ = false;
        bgr_    = bool_or(this->config(), "do_flip_channel_order", true);
    }
};

class JinaCLIP final : public StandardImageProcessor {
public:
    explicit JinaCLIP(Json config) : StandardImageProcessor(convert(std::move(config))) {}

private:
    static Json convert(Json c) {
        const Json   size = c.value("size", Json(512));
        const auto   mode = string_or(c, "resize_mode");
        c["size"]         = mode == "squash" ? Json{ { "width", size }, { "height", size } } : Json{ { mode == "shortest" ? "shortest_edge" : "longest_edge", size } };
        c["resample"]     = string_or(c, "interpolation") == "bicubic" ? 3 : 2;
        c["crop_size"]    = size;
        c["do_center_crop"] = c["do_normalize"] = true;
        return c;
    }
};

template <class T> void add(Registry & registry, std::initializer_list<const char *> names) {
    for (const std::string name : names) registry.add_image_processor(name + "ImageProcessor", [](const Json & config) { return std::make_shared<T>(config); });
}

} // namespace

TFCPP_REGISTER(image_processors) {
    add<StandardImageProcessor>(registry, { "ViT", "Beit", "DeiT", "Segformer", "OwlViT", "Pvt", "DINOv3ViT", "Sapiens", "CHMv2" });
    add<ShorterSide>(registry, { "CLIP", "ChineseCLIP", "Bit", "Siglip", "MobileNetV1", "MobileNetV2", "MobileNetV3", "MobileNetV4" });
    add<MobileViT>(registry, { "MobileViT" });
    add<EfficientNet>(registry, { "EfficientNet" });
    add<Levit>(registry, { "Levit" });
    add<ConvNext>(registry, { "ConvNext" });
    add<DPT>(registry, { "DPT" });
    add<GLPN>(registry, { "GLPN" });
    add<Detr>(registry, { "Detr", "ConditionalDetr", "DeformableDetr", "RTDetr", "GroundingDino" });
    add<Yolos>(registry, { "Yolos" });
    add<MaskFormer>(registry, { "MaskFormer", "Mask2Former" });
    add<Donut>(registry, { "Donut" });
    add<Nougat>(registry, { "Nougat" });
    add<Swin2SR>(registry, { "Swin2SR" });
    add<Owlv2>(registry, { "Owlv2" });
    add<ImageFeatureExtractor>(registry, { "Image" });
    add<JinaCLIP>(registry, { "JinaCLIP" });
}

} // namespace transformers
