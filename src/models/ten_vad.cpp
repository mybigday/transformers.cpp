#include "core/register.h"
#include "models/common/voice_activity_stream.h"

namespace transformers {

namespace {

// Reads the features of the last few windows, and has a memory of four tensors.
class TenVad final : public VoiceActivityModel {
public:
    explicit TenVad(ModelContext & context) : graphs_(frame_model(context)), processor_(context.processor()) {
        const auto & c = processor_->feature_extractor().config();
        hop_           = c.value("hop_size", size_t(256));
        windows_       = c.value("context_window_len", size_t(3));
        const size_t window = c.value("window_size", size_t(768));
        if (!hop_ || !windows_ || window < hop_) throw Error("invalid window of TEN VAD");
        context_ = windows_ * hop_ - 2 * hop_ + window;
    }

    size_t frame_length(int) const override { return hop_; }

    std::unique_ptr<Stream> stream(int sampling_rate) const override {
        if (sampling_rate != processor_->feature_extractor().sampling_rate()) throw Error("the model does not know audio with " + std::to_string(sampling_rate) + " samples per second");
        return std::make_unique<Frames>(*this);
    }

private:
    class Frames final : public FrameStream {
    public:
        explicit Frames(const TenVad & model) : FrameStream(model.hop_, model.context_), model_(model), run_(model.graphs_->session("model").bind()) {
            Session & graph = model.graphs_->session("model");
            for (const auto & [input, output] : kState) {
                run_->input(input, empty_state(graph, input));
                run_->output(output, Place::device);
            }
            run_->output("output_1", Place::cpu);
        }

    protected:
        std::vector<float> run(const float * samples, size_t frames) override {
            const auto & extractor = model_.processor_->feature_extractor();
            const Tensor features  = extractor({ std::vector<float>(samples, samples + context_ + frames * frame_), extractor.sampling_rate() }).at("features")->to_cpu();
            const auto   size      = static_cast<size_t>(features.shape()[2]);
            const auto   windows   = static_cast<int64_t>(model_.windows_);
            std::vector<float> out;
            for (size_t i = 0; i < frames; ++i) {
                run_->input("input_1", make_value(from_float(model_.graphs_->session("model").inputs().at(0), { 1, windows, static_cast<int64_t>(size) }, features.as<float>() + i * size)));
                run_->run();
                out.push_back(to_float(*run_->value("output_1")).as<float>()[0]);
                for (const auto & [input, output] : kState) run_->input(input, run_->value(output));
            }
            return out;
        }

    private:
        static constexpr std::pair<const char *, const char *> kState[] = { { "input_2", "output_2" }, { "input_3", "output_3" }, { "input_6", "output_6" }, { "input_7", "output_7" } };

        const TenVad &           model_;
        std::unique_ptr<Binding> run_;
    };

    std::shared_ptr<Model>           graphs_;
    std::shared_ptr<const Processor> processor_;
    size_t                           hop_, windows_, context_;
};

} // namespace

TFCPP_REGISTER(ten_vad) {
    registry.add<VoiceActivityModel>({
        "ten_vad",
        [](const ModelContext & c) { return c.has_type({ "ten_vad" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<TenVad>(c); },
    });
}

} // namespace transformers
