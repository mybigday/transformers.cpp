#include "models/common/offline_transducer.h"
#include "core/register.h"

namespace transformers {

// A Zapformer, the successor of the Zipformer, with a decoder that also says how many frames to go on. The graphs have
// all that is special about it.
TFCPP_REGISTER(zapformer_tdt) {
    registry.add<AlignedSpeechModel>({
        "zapformer_tdt",
        [](const ModelContext & c) { return c.model_type() == "zapformer_tdt" && has_transducer(c); },
        [](ModelContext & c) { return std::make_unique<OfflineTransducer>(c); },
    });
}

} // namespace transformers
