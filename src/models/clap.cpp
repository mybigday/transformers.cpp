#include "core/register.h"
#include "models/common/single_graph.h"

namespace transformers {

namespace {

// Says how well texts fit to audio.
class CLAP final : public ZeroShotAudioClassificationModel {
public:
    explicit CLAP(ModelContext & context) : graph_(context) {}
    Tensor logits(const ValueMap & features, const ValueMap & tokens) override {
        ValueMap values = features;
        values.insert(tokens.begin(), tokens.end());
        return graph_.run(values, { "logits_per_audio" });
    }

private:
    SingleGraph graph_;
};

} // namespace

TFCPP_REGISTER(clap) {
    registry.add<ZeroShotAudioClassificationModel>({
        "clap",
        [](const ModelContext & c) { return c.has_type({ "clap" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<CLAP>(c); },
    });
}

} // namespace transformers
