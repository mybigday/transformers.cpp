#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"

namespace transformers {

namespace {

// A token for each patch of the image that the image processor of the vision encoder makes
class LlavaProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const Shape       shape = values.at("pixel_values")->shape();
        const int64_t     patch = integer({ "patch_size" }, 14);
        const std::string image = token("image_token", "<image>");
        if (patch < 1) throw Error("invalid 'patch_size' in processor_config.json");
        int64_t tokens = shape.at(shape.size() - 2) / patch * (shape.back() / patch) + integer({ "num_additional_image_tokens" }, 0);
        if (string_or(config(), "vision_feature_select_strategy") == "default") --tokens; // without that of the class
        replace_each(prompt.text, image, images.size(), [&](size_t) { return repeat(image, tokens); });
    }
};

class PaliGemmaProcessor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

private:
    // The images, the start token, what to do, and a line break. The prompt can do without the tokens of the images.
    void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const override {
        values.merge(image_processor()(images));
        const std::string image = "<image>", tokens = repeat(image, find_integer(image_processor().config(), { "image_seq_length" }).value_or(256));
        const std::string bos   = tokenizer().special_token("bos_token").value_or("<bos>");
        std::string       head;
        if (const size_t last = prompt.text.rfind(image); last != std::string::npos) {
            head = prompt.text.substr(0, last + image.size());
            prompt.text.erase(0, head.size());
            replace_each(head, image, images.size(), [&](size_t) { return tokens; });
        } else {
            head = repeat(tokens, static_cast<int64_t>(images.size()));
        }
        prompt = { head + bos + prompt.text + "\n", false };
    }
};

} // namespace

TFCPP_REGISTER(llava_processor) {
    registry.add_processor("LlavaProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<LlavaProcessor>(c, std::move(parts)); });
    registry.add_processor("PaliGemmaProcessor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<PaliGemmaProcessor>(c, std::move(parts)); });
}

} // namespace transformers
