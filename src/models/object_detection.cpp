#include "core/register.h"
#include "math/softmax.h"
#include "models/common/boxes.h"
#include "models/common/single_graph.h"
#include "transformers/error.h"

#include <algorithm>

// DETR and the models that came after it, which make a fixed number of boxes.
namespace transformers {

namespace {

class DetectionTransformer final : public ObjectDetectionModel {
public:
    // `focal`: the probabilities of the labels do not depend on each other, and one box can have several labels.
    // Otherwise the last label means that there is no object.
    DetectionTransformer(ModelContext & context, bool focal) : graph_(context), focal_(focal) {}

    std::vector<FoundObject> detect(const ValueMap & image, float threshold) override {
        const ValueMap out    = graph_.run_images(image);
        const Tensor   logits = SingleGraph::get(out, { "logits" }), boxes = SingleGraph::get(out, { "pred_boxes" });
        const Shape    shape  = logits.shape();
        if (shape.size() != 3 || shape[0] != 1 || shape[2] < 1 || boxes.shape() != Shape{ 1, shape[1], 4 }) throw Error("expected logits and a box for each query");
        const auto               queries = static_cast<size_t>(shape[1]), labels = static_cast<size_t>(shape[2]);
        std::vector<FoundObject> found;
        for (size_t q = 0; q < queries; ++q) {
            const float * x   = logits.as<float>() + q * labels;
            const Box     box = corners(boxes.as<float>() + q * 4);
            if (focal_) {
                for (size_t l = 0; l < labels; ++l) {
                    if (const float score = math::sigmoid(x[l]); score > threshold) found.push_back({ l, score, box });
                }
            } else {
                const auto   scores = math::softmax(x, labels);
                const size_t best   = static_cast<size_t>(std::max_element(scores.begin(), scores.end() - 1) - scores.begin());
                if (best + 1 < labels && scores[best] > threshold) found.push_back({ best, scores[best], box });
            }
        }
        if (focal_ && found.size() > queries) { // never more than this
            std::stable_sort(found.begin(), found.end(), [](const FoundObject & a, const FoundObject & b) { return a.score > b.score; });
            found.resize(queries);
        }
        return found;
    }

private:
    SingleGraph graph_;
    bool     focal_;
};

} // namespace

TFCPP_REGISTER(object_detection_models) {
    registry.add<ObjectDetectionModel>({
        "DETR",
        [](const ModelContext & c) { return c.has_type({ "detr", "table-transformer", "yolos" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<DetectionTransformer>(c, false); },
    });
    registry.add<ObjectDetectionModel>({
        "RT-DETR",
        [](const ModelContext & c) { return c.has_type({ "conditional_detr", "d_fine", "deformable_detr", "rf_detr", "rt_detr", "rt_detr_v2" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<DetectionTransformer>(c, true); },
    });
}

} // namespace transformers
