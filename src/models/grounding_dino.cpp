#include "core/register.h"
#include "math/softmax.h"
#include "models/common/boxes.h"
#include "models/common/single_graph.h"
#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers {

namespace {

// Reads all labels as one text, "a cat. a remote control.", and says for each box which tokens are about it.
class GroundingDino final : public ZeroShotObjectDetectionModel {
public:
    explicit GroundingDino(ModelContext & context) : graph_(context) {}

    std::vector<FoundObject> detect(const ValueMap & image, const std::vector<std::string> & labels, const Tokenizer & tokenizer, float threshold) override {
        std::string         text;
        std::vector<size_t> ends; // of the labels in the text
        for (const auto & label : labels) {
            std::string part = trim(lowercase_ascii(label));
            while (remove_suffix(part, ".")) {}
            text += (text.empty() ? "" : " ") + part;
            ends.push_back(text.size());
            text += ".";
        }
        EncodeOptions encode;
        encode.offsets          = true;
        const Encoding encoding = tokenizer.encode(text, std::nullopt, encode);
        ValueMap       values   = make_batch(tokenizer, { encoding });
        values.insert(image.begin(), image.end());
        const ValueMap out    = graph_.run_images(values);
        const Tensor   logits = SingleGraph::get(out, { "logits" }), boxes = SingleGraph::get(out, { "pred_boxes" });
        const Shape    shape  = logits.shape();
        if (shape.size() != 3 || shape[0] != 1 || boxes.shape() != Shape{ 1, shape[1], 4 }) throw Error("expected logits and a box for each query");
        const auto tokens = static_cast<size_t>(shape[2]);
        if (encoding.size() > tokens) throw Error("the labels have more tokens than the " + std::to_string(tokens) + " that the model can read");

        std::vector<FoundObject> found;
        for (size_t q = 0; q < static_cast<size_t>(shape[1]); ++q) {
            const float * x     = logits.as<float>() + q * tokens;
            const float   score = math::sigmoid(*std::max_element(x, x + tokens));
            if (!(score > threshold)) continue;
            // The label with the token that fits best
            std::optional<size_t> best, label;
            for (size_t t = 0; t < encoding.size(); ++t) {
                if (encoding.special_tokens_mask[t] || (best && x[t] <= x[*best])) continue;
                const auto end = std::upper_bound(ends.begin(), ends.end(), encoding.offsets[t].start);
                if (end == ends.end() || encoding.offsets[t].end > *end) continue; // a full stop
                best  = t;
                label = static_cast<size_t>(end - ends.begin());
            }
            if (label) found.push_back({ *label, score, corners(boxes.as<float>() + q * 4) });
        }
        return found;
    }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(grounding_dino) {
    registry.add<ZeroShotObjectDetectionModel>({
        "grounding-dino",
        [](const ModelContext & c) { return c.has_type({ "grounding-dino" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<GroundingDino>(c); },
    });
}

} // namespace transformers
