#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "processor/standard_image.h"
#include "transformers/registry.h"
#include "utils/json.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace {

// Can also cut a long image into parts, which follow it in pixel_values. num_crops [images] says how many.
class Gemma3ImageProcessor final : public StandardImageProcessor {
public:
    explicit Gemma3ImageProcessor(nlohmann::json json) : StandardImageProcessor(std::move(json)) {
        least_ = std::max<int64_t>(1, find_integer(config(), { "pan_and_scan_min_crop_size" }).value_or(256));
        most_  = std::max<int64_t>(1, find_integer(config(), { "pan_and_scan_max_num_crops" }).value_or(4));
        if (const auto it = config().find("pan_and_scan_min_ratio_to_activate"); it != config().end() && it->is_number()) ratio_ = it->get<double>();
    }

    ValueMap operator()(const std::vector<Image> & images) const override {
        std::vector<Image>   all;
        std::vector<int64_t> counts;
        for (const auto & image : images) {
            all.push_back(image);
            const size_t before = all.size();
            if (bool_or(config(), "do_pan_and_scan", false)) add_crops(image, all);
            counts.push_back(static_cast<int64_t>(all.size() - before));
        }
        ValueMap out     = StandardImageProcessor::operator()(all);
        out["num_crops"] = numbers({ static_cast<int64_t>(counts.size()) }, counts);
        return out;
    }

private:
    void add_crops(const Image & image, std::vector<Image> & out) const {
        check(image);
        const int64_t longer = std::max(image.width, image.height), shorter = std::min(image.width, image.height);
        const double  ratio = static_cast<double>(longer) / static_cast<double>(shorter);
        if (ratio < ratio_) return;
        const int64_t count = std::min(most_, std::max<int64_t>(2, std::min(longer / least_, static_cast<int64_t>(std::floor(ratio + 0.5))))), length = (longer + count - 1) / count;
        if (std::min(length, shorter) < least_) return;
        const bool wide = image.width >= image.height;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t at = i * length, size = std::min(length, longer - at);
            out.push_back(wide ? crop(image, at, 0, { size, shorter }) : crop(image, 0, at, { shorter, size }));
        }
    }

    int64_t least_, most_;
    double  ratio_ = 1.2;
};

class Gemma3Processor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const int64_t *   crops = numbers_of(values, "num_crops");
        const std::string begin = token("boi_token", "<start_of_image>"), image = token("image_token", "<image_soft_token>");
        const std::string all   = "\n\n" + begin + repeat(image, integer({ "image_seq_length" }, 256)) + token("eoi_token", "<end_of_image>") + "\n\n";
        replace_each(prompt.text, begin, images.size(), [&](size_t i) {
            if (crops[i] == 0) return all;
            std::string out = "Here is the original image " + all + " and here are some crops to help you see better";
            for (int64_t c = 0; c < crops[i]; ++c) out += " " + all;
            return out;
        });
    }
};

} // namespace

TFCPP_REGISTER(gemma3_processor) {
    registry.add_image_processor("Gemma3ImageProcessor", [](const nlohmann::json & c) { return std::make_shared<Gemma3ImageProcessor>(c); });
    registry.add_processor("Gemma3Processor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Gemma3Processor>(c, std::move(parts)); });
}

} // namespace transformers
