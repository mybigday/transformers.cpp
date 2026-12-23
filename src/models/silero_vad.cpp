#include "core/register.h"
#include "models/common/voice_activity_stream.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace {

class SileroVad final : public VoiceActivityModel {
public:
    explicit SileroVad(ModelContext & context) : graphs_(frame_model(context)) {
        const auto & c = context.config();
        const auto   rates = c.find("sampling_rate");
        if (rates != c.end()) rates_ = rates->is_array() ? rates->get<std::vector<int>>() : std::vector<int>{ rates->get<int>() };
        hop_    = c.value("hop_size_ms", 32.0);
        window_ = c.value("window_size_ms", hop_); // older versions have no context
        if (!(hop_ > 0) || window_ < hop_) throw Error("invalid window of Silero VAD");
    }

    size_t frame_length(int sampling_rate) const override { return samples(hop_, sampling_rate); }

    std::unique_ptr<Stream> stream(int sampling_rate) const override {
        if (std::find(rates_.begin(), rates_.end(), sampling_rate) == rates_.end()) throw Error("the model does not know audio with " + std::to_string(sampling_rate) + " samples per second");
        const size_t frame = frame_length(sampling_rate);
        return std::make_unique<Frames>(graphs_->session("model"), frame, samples(window_, sampling_rate) - frame, sampling_rate);
    }

private:
    static size_t samples(double ms, int sampling_rate) { return static_cast<size_t>(std::lround(ms * sampling_rate / 1000)); }

    class Frames final : public FrameStream {
    public:
        Frames(Session & graph, size_t frame, size_t context, int sampling_rate) : FrameStream(frame, context), run_(graph.bind()) {
            const auto & inputs = graph.inputs();
            const auto   input  = std::find_if(inputs.begin(), inputs.end(), [](const auto & i) { return i.name == "input"; });
            if (input == inputs.end()) throw Error("the model has no input 'input'");
            input_ = *input;
            run_->input("sr", make_value(to_integers(DType::i64, {}, { sampling_rate })));
            run_->input("state", empty_state(graph, "state"));
            run_->output("output", Place::cpu);
            run_->output("stateN", Place::device);
        }

    protected:
        std::vector<float> run(const float * samples, size_t frames) override {
            const Shape        shape{ 1, static_cast<int64_t>(context_ + frame_) };
            std::vector<float> out;
            for (size_t i = 0; i < frames; ++i) {
                run_->input("input", make_value(from_float(input_, shape, samples + i * frame_)));
                run_->run();
                out.push_back(to_float(*run_->value("output")).as<float>()[0]);
                run_->input("state", run_->value("stateN"));
            }
            return out;
        }

    private:
        std::unique_ptr<Binding> run_;
        ValueInfo                input_;
    };

    std::shared_ptr<Model> graphs_;
    std::vector<int>       rates_{ 16000 };
    double                 hop_, window_;
};

} // namespace

TFCPP_REGISTER(silero_vad) {
    registry.add<VoiceActivityModel>({
        "silero_vad",
        [](const ModelContext & c) { return c.has_type({ "silero_vad" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<SileroVad>(c); },
    });
}

} // namespace transformers
