#include "models/common/offline_transducer.h"
#include "core/register.h"

namespace transformers {

// A Zipformer that hears a whole window at once, with a decoder that also says how many frames to go on. The graphs
// have all that is special about it.
TFCPP_REGISTER(zipformer_tdt) {
    registry.add<AlignedSpeechModel>({
        "zipformer_tdt",
        [](const ModelContext & c) { return c.model_type() == "zipformer_tdt" && has_transducer(c); },
        [](ModelContext & c) { return std::make_unique<OfflineTransducer>(c); },
    });
}

} // namespace transformers
