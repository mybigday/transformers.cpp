#include "core/register.h"
#include "models/common/multimodal_model.h"

// Language models that see or hear and have nothing special about it: LLaVA and its relatives, Idefics3 and SmolVLM,
// LFM2-VL, Gemma 3 to 4, PaliGemma, Pixtral, Ultravox, Voxtral, Granite Speech, ...
namespace transformers {

TFCPP_REGISTER(multimodal_lm) {
    registry.add<MultimodalLanguageModel>({
        "language model with encoders for images or audio",
        [](const ModelContext & c) {
            return MultimodalModel::matches(c) && !c.has_type({ "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "glm4v", "glm46v", "glm_ocr", "voxtral_realtime" });
        },
        [](ModelContext & c) { return std::make_unique<MultimodalModel>(c); },
    });
}

} // namespace transformers
