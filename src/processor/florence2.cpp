#include "core/register.h"
#include "processor/multimodal_processor.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cstdlib>

namespace transformers {

namespace {

// The model knows some tasks by questions, which the config has for names such as <CAPTION> or <OD>. Features of the
// image have no tokens in the text.
class Florence2Processor final : public MultimodalProcessor {
public:
    using MultimodalProcessor::MultimodalProcessor;

    // Names with the places of things after them, which are tokens for thousandths of the width and height
    std::vector<ImageRegion> find_regions(const std::vector<int64_t> & ids, const std::string & prompt, const Image & image) const override {
        DecodeOptions options;
        options.skip_special_tokens = false; // which these are
        std::string text = tokenizer().decode(ids, options);
        for (const char * token : { "<s>", "</s>", "<pad>", "<poly>", "</poly>", "<sep>" }) text = replace_text(text, token, " ");

        // How many places belong together: 4 for a box, 8 for the corners of a line of text, and all of them for a shape
        std::string type;
        if (const auto * types = find_object(image_processor().config(), "tasks_answer_post_processing_type")) {
            for (const auto & task : types->items()) {
                if (prompt.find(task.key()) != std::string::npos && task.value().is_string()) type = task.value().get<std::string>();
            }
        }
        const size_t                  size = type == "ocr" ? 8 : type == "polygons" ? 0 : 4;
        static const std::string_view kPlace = "<loc_";
        std::vector<ImageRegion>      out;
        std::string                   label;
        for (size_t at = 0, first; at < text.size() && (first = text.find(kPlace, at)) != std::string::npos;) {
            if (const auto name = trim(text.substr(at, first - at)); !name.empty()) label = name;
            std::vector<double> places;
            for (at = first; text.compare(at, kPlace.size(), kPlace) == 0;) {
                places.push_back((std::strtod(text.c_str() + at + kPlace.size(), nullptr) + 0.5) / 1000);
                at = std::min(text.size(), text.find_first_not_of(' ', std::min(text.size(), text.find('>', at)) + 1));
            }
            const size_t each = size && places.size() % size == 0 ? size : places.size() / 2 * 2;
            for (size_t from = 0; each && from + each <= places.size(); from += each) {
                ImageRegion region{ label, {} };
                for (size_t i = from; i < from + each; i += 2) region.corners.emplace_back(places[i] * image.width, places[i + 1] * image.height);
                out.push_back(std::move(region));
            }
        }
        return out;
    }

private:
    void add_images(const std::vector<Image> & images, Prompt &, ValueMap & values) const override {
        if (images.size() != 1) throw Error("the model takes one image");
        values.merge(image_processor()(images));
    }

    void finish(Prompt & prompt) const override {
        const auto & c = image_processor().config();
        if (const auto * alone = find_object(c, "task_prompts_without_inputs")) {
            if (const auto it = alone->find(trim(prompt.text)); it != alone->end() && it->is_string()) {
                prompt.text = it->get<std::string>();
                return;
            }
        }
        if (const auto * with = find_object(c, "task_prompts_with_input")) {
            for (const auto & task : with->items()) {
                if (prompt.text.find(task.key()) == std::string::npos || !task.value().is_string()) continue;
                prompt.text = replace_text(task.value().get<std::string>(), "{input}", replace_text(prompt.text, task.key(), ""));
                return;
            }
        }
    }
};

} // namespace

TFCPP_REGISTER(florence2_processor) {
    registry.add_processor("Florence2Processor", [](const nlohmann::json & c, Processor::Components parts) { return std::make_shared<Florence2Processor>(c, std::move(parts)); });
}

} // namespace transformers
