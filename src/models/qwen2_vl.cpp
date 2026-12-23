#include "core/register.h"
#include "models/common/multimodal_model.h"
#include "transformers/error.h"
#include "utils/json.h"

#include <algorithm>

namespace transformers {

namespace {

// Models in which the tokens of an image have places in time, down and across. Also the later ones of Qwen, and GLM.
class Qwen2VL final : public MultimodalModel {
public:
    explicit Qwen2VL(ModelContext & context) : MultimodalModel(context) {
        const auto * vision = find_object(context.config(), "vision_config");
        merge_              = std::max<int64_t>(1, vision ? find_integer(*vision, { "spatial_merge_size" }).value_or(2) : 2);
    }

private:
    ValuePtr positions(const std::vector<int64_t> & ids, const ValueMap & inputs) const override {
        const auto it = inputs.find("image_grid_thw");
        if (it == inputs.end()) return nullptr;
        const Tensor grids = it->second->to_cpu();
        const size_t count = ids.size(), images = grids.count() / 3;
        Tensor       out(DType::i64, { 3, 1, static_cast<int64_t>(count) });
        int64_t *    time = out.as<int64_t>(), *down = time + count, *across = down + count;
        int64_t      next = 0;
        size_t       image = 0;
        for (size_t i = 0; i < count;) {
            if (ids[i] != image_token()) {
                time[i] = down[i] = across[i] = next++;
                ++i;
                continue;
            }
            if (image == images) throw Error("the prompt has more images than it was given");
            const int64_t * grid = grids.as<int64_t>() + 3 * image++;
            const int64_t   t = grid[0], h = grid[1] / merge_, w = grid[2] / merge_;
            if (i + static_cast<size_t>(t * h * w) > count) throw Error("the prompt ends in the middle of an image");
            for (int64_t k = 0; k < t * h * w; ++k, ++i) {
                time[i]   = next + k / (h * w);
                down[i]   = next + k / w % h;
                across[i] = next + k % w;
            }
            next += std::max({ t, h, w });
        }
        return make_value(std::move(out));
    }

    int64_t merge_;
};

} // namespace

TFCPP_REGISTER(qwen2_vl) {
    registry.add<MultimodalLanguageModel>({
        "qwen2_vl",
        [](const ModelContext & c) { return MultimodalModel::matches(c) && c.has_type({ "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "glm4v", "glm46v", "glm_ocr" }); },
        [](ModelContext & c) { return std::make_unique<Qwen2VL>(c); },
    });
}

} // namespace transformers
