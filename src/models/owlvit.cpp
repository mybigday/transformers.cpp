#include "core/register.h"
#include "math/softmax.h"
#include "models/common/boxes.h"
#include "models/common/single_graph.h"
#include "transformers/error.h"

namespace transformers {

namespace {

// A box for each patch of the image, and how well each text fits to it.
class OwlViT final : public ZeroShotObjectDetectionModel {
public:
    explicit OwlViT(ModelContext & context) : graph_(context) {}

    std::vector<FoundObject> detect(const ValueMap & image, const std::vector<std::string> & labels, const Tokenizer & tokenizer, float threshold) override {
        ValueMap values = encode_batch(tokenizer, std::vector<TextInput>(labels.begin(), labels.end()));
        values.insert(image.begin(), image.end());
        const ValueMap out    = graph_.run_images(values);
        const Tensor   logits = SingleGraph::get(out, { "logits" }), boxes = SingleGraph::get(out, { "pred_boxes" });
        const Shape    shape  = logits.shape();
        if (shape.size() != 3 || shape[0] != 1 || shape[2] != static_cast<int64_t>(labels.size()) || boxes.shape() != Shape{ 1, shape[1], 4 }) {
            throw Error("expected logits for each label and a box for each patch");
        }
        std::vector<FoundObject> found;
        const float *            x = logits.as<float>();
        for (size_t patch = 0; patch < static_cast<size_t>(shape[1]); ++patch) {
            for (size_t l = 0; l < labels.size(); ++l) {
                if (const float score = math::sigmoid(*x++); score > threshold) found.push_back({ l, score, corners(boxes.as<float>() + patch * 4) });
            }
        }
        return found;
    }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(owlvit) {
    registry.add<ZeroShotObjectDetectionModel>({
        "owlvit",
        [](const ModelContext & c) { return c.has_type({ "owlvit", "owlv2" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<OwlViT>(c); },
    });
}

} // namespace transformers
