#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "processor/standard_image.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <cmath>
#include <regex>

namespace transformers {

namespace {

constexpr int64_t kSide = 336;

// All of the image in small, and then its parts: pixel_values [images, parts, 3, 336, 336], where missing parts are 0, and
// image_sizes [images, 2], the height and width of the parts together. num_img_tokens [images] says how many tokens each
// image becomes.
class Phi3VImageProcessor final : public StandardImageProcessor {
public:
    explicit Phi3VImageProcessor(nlohmann::json json) : StandardImageProcessor(std::move(json)) {
        crops_  = find_integer(config(), { "num_crops" }).value_or(1);
        tokens_ = find_integer(config(), { "num_img_tokens" }).value_or(144);
        if (crops_ < 1 || tokens_ < 1) throw Error("invalid configuration of Phi3VImageProcessor");
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        if (images.empty()) throw Error("the image processor got no image");
        const auto           count = static_cast<int64_t>(images.size());
        constexpr auto       side = static_cast<size_t>(kSide), plane = side * side;
        const auto           parts = static_cast<size_t>(crops_) + 1;
        const Table          colours = table();
        Tensor               pixels(DType::f32, { count, crops_ + 1, 3, kSide, kSide });
        std::vector<int64_t> sizes, tokens;
        std::vector<float>   planes;
        for (size_t i = 0; i < images.size(); ++i) {
            check(images[i]);
            const Image  rgb = divisible(to_rgb(images[i]));
            const auto   width = static_cast<size_t>(rgb.width), height = static_cast<size_t>(rgb.height), across = width / side, down = height / side;
            float *      to = pixels.as<float>() + i * parts * 3 * plane;
            if (across * down + 1 > parts) throw Error("the image has too many parts");
            planes.resize(3 * width * height);
            write_planes(rgb, colours, planes.data(), width, width * height);
            for (size_t c = 0; c < 3; ++c) math::interpolate(planes.data() + c * width * height, width, height, to + c * plane, side, side, true);
            for (size_t p = 0; p < across * down; ++p) {
                write_planes(crop(rgb, static_cast<int64_t>(p % across * side), static_cast<int64_t>(p / across * side), { kSide, kSide }), colours, to + (p + 1) * 3 * plane, side, plane);
            }
            const auto rows = static_cast<int64_t>(down), columns = static_cast<int64_t>(across);
            sizes.insert(sizes.end(), { rows * kSide, columns * kSide });
            tokens.push_back((rows * columns + 1) * tokens_ + 1 + static_cast<int64_t>(static_cast<double>(rows + 1) * std::sqrt(static_cast<double>(tokens_))));
        }
        return { { "pixel_values", make_value(std::move(pixels)) }, { "image_sizes", numbers({ count, 2 }, sizes) }, { "num_img_tokens", numbers({ count }, tokens) } };
    }

private:
    // As large as so many parts allow, with a white border that makes the sides multiples of that of a part
    Image divisible(const Image & image) const {
        const bool   tall  = image.width < image.height;
        const double longer = std::max(image.width, image.height), ratio = longer / std::min(image.width, image.height);
        int64_t      scale = 1;
        while (scale * static_cast<int64_t>(std::ceil(static_cast<double>(scale) / ratio)) <= crops_) ++scale;
        --scale;
        const int64_t length = scale * kSide, width = std::max<int64_t>(1, static_cast<int64_t>(static_cast<double>(length) / ratio)), padded = (width + kSide - 1) / kSide * kSide, before = (padded - width) / 2;
        const Image   small = resize(image, tall ? Size{ width, length } : Size{ length, width }, math::Filter::bilinear);
        Image         out   = make_image(tall ? Size{ padded, length } : Size{ length, padded }, 3, 255);
        const auto    row   = static_cast<size_t>(small.width) * 3;
        for (int y = 0; y < small.height; ++y) {
            const size_t at = tall ? static_cast<size_t>(y) * static_cast<size_t>(out.width) + static_cast<size_t>(before) : (static_cast<size_t>(y) + static_cast<size_t>(before)) * static_cast<size_t>(out.width);
            std::copy_n(small.pixels.data() + static_cast<size_t>(y) * row, row, out.pixels.data() + at * 3);
        }
        return out;
    }

    int64_t crops_, tokens_;
};

class Phi3VProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    // The prompt has <|image_1|>, <|image_2|>, ... for the images.
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const int64_t *         counts = numbers_of(values, "num_img_tokens");
        static const std::regex kImage("<\\|image_([0-9]{1,6})\\|>");
        std::string             out;
        std::vector<bool>       seen(images.size());
        auto                    from = prompt.text.cbegin();
        for (std::sregex_iterator it(prompt.text.begin(), prompt.text.end(), kImage), end; it != end; ++it) {
            const size_t number = std::stoul((*it)[1].str());
            // The features go into the text in the order of the images.
            if (number == 0 || number > images.size() || seen[number - 1] || (number > 1 && !seen[number - 2])) throw Error("the prompt must have <|image_1|> to <|image_" + std::to_string(images.size()) + "|> in this order");
            seen[number - 1] = true;
            out.append(from, (*it)[0].first);
            out += repeat("<|image|>", counts[number - 1]);
            from = (*it)[0].second;
        }
        if (!std::all_of(seen.begin(), seen.end(), [](bool s) { return s; })) throw Error("the prompt must have <|image_1|> to <|image_" + std::to_string(images.size()) + "|> in this order");
        out.append(from, prompt.text.cend());
        prompt.text = std::move(out);
    }
};

} // namespace

TFCPP_REGISTER(phi3_v_processor) {
    registry.add_image_processor("Phi3VImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Phi3VImageProcessor>(c); });
    registry.add_processor("Phi3VProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Phi3VProcessor>(c, std::move(parts)); });
}

} // namespace transformers
