#include "models/common/ctc_model.h"
#include "core/register.h"
#include "utils/tensor_conversion.h"

namespace transformers {

namespace {

class ParakeetCtc final : public CtcModel {
public:
    using CtcModel::CtcModel;

private:
    // Leaves out the frames at the end that the mask hides. Nothing needs them when there is one input, and exported models
    // can fail on them: a frame that sees no other one gets NaN from its attention, which then spreads to all the others.
    void prepare(ValueMap & values) const override {
        const auto it = values.find("attention_mask"), features = values.find("input_features");
        if (it == values.end() || features == values.end()) return;
        const Tensor  mask = it->second->to_cpu(), all = features->second->to_cpu();
        const int64_t frames = mask.shape().at(1);
        int64_t       used   = frames;
        while (used > 0 && mask.as<int64_t>()[used - 1] == 0) --used;
        if (used == frames || used == 0 || mask.shape()[0] != 1 || all.shape().size() != 3 || all.shape()[1] != frames) return;
        values["input_features"] = make_value(view(all, { 1, used, all.shape()[2] }));
        values["attention_mask"] = make_value(view(mask, { 1, used }));
    }
};

} // namespace

TFCPP_REGISTER(parakeet_ctc) {
    registry.add<AlignedSpeechModel>({
        "parakeet_ctc",
        [](const ModelContext & c) { return c.model_type() == "parakeet_ctc" && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<ParakeetCtc>(c); },
    });
}

} // namespace transformers
