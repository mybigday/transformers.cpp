#include "models/common/ctc_model.h"
#include "core/register.h"

#include <algorithm>
#include <iterator>

namespace transformers {

// wav2vec2, and the models whose ...ForCTC classes have the same inputs and outputs.
TFCPP_REGISTER(wav2vec2) {
    registry.add<AlignedSpeechModel>({
        "wav2vec2",
        [](const ModelContext & c) {
            static const std::string kTypes[] = { "wav2vec2", "wav2vec2-bert", "hubert", "wavlm", "unispeech", "unispeech-sat" };
            return std::find(std::begin(kTypes), std::end(kTypes), c.model_type()) != std::end(kTypes) && c.has_architecture("ForCTC") && c.has_graph("model");
        },
        [](ModelContext & c) { return std::make_unique<CtcModel>(c); },
    });
}

} // namespace transformers
