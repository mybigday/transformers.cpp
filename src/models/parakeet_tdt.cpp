#include "models/common/check_speech_options.h"
#include "common/transducer.h"
#include "core/register.h"
#include "math/kernels.h"
#include "transformers/error.h"

#include <algorithm>

namespace transformers {

namespace {

// Parakeet TDT, a transducer that also says how many frames to go on after each token.
class ParakeetTdt final : public AlignedSpeechModel {
public:
    explicit ParakeetTdt(ModelContext & context) : graphs_(load_transducer(context)) {
        const auto & c = context.config();
        try {
            blank_     = c.at("blank_token_id").get<int64_t>();
            durations_ = c.at("durations").get<std::vector<size_t>>();
            size_      = c.at("decoder_hidden_size").get<int64_t>();
            layers_    = c.value("num_decoder_layers", int64_t(1));
            most_      = c.value("max_symbols_per_step", size_t(10));
        } catch (const nlohmann::json::exception & e) {
            throw Error(std::string("config.json is not that of a Parakeet TDT model: ") + e.what());
        }
        if (durations_.empty() || most_ == 0) throw Error("config.json is not that of a Parakeet TDT model");
    }

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override {
        check_only_transcribes(options, "parakeet_tdt");
        return std::make_unique<Search>(*this);
    }

private:
    // Long audio is encoded in windows, but decoded as one: the search does not notice where they meet.
    class Search final : public Stream {
    public:
        explicit Search(const ParakeetTdt & model) : model_(model), decoder_(model.graphs_.search->session("decoder").bind()), joint_(model.graphs_.search->session("joint").bind()) {
            // The decoder begins with a blank, and zeros as its state.
            const Session & graph = model.graphs_.search->session("decoder");
            ids_                  = graph.input_info("input_ids").dtype;
            rank_                 = model.graphs_.search->session("joint").input_info("encoder_hidden_states").shape.size();
            for (const auto & [past, present] : kStates) {
                decoder_->input(past, make_value(Tensor(graph.input_info(past).dtype, { model.layers_, 1, model.size_ })));
                decoder_->output(present, Place::device);
            }
            decoder_->output("decoder_hidden_states", Place::device);
            for (const char * name : { "token_logits", "duration_logits" }) joint_->output(name, Place::cpu);
            predict(model.blank_);
        }

        size_t encode(const ValueMap & features) override {
            const auto encoded = model_.graphs_.encoder->run("encoder", features);
            hidden_            = to_float(*encoded.at("last_hidden_state"));
            const Tensor length = encoded.at("encoder_lengths")->to_cpu();
            return std::min(static_cast<size_t>(hidden_.shape().at(1)), static_cast<size_t>(std::max<int64_t>(0, length.as<int64_t>()[0])));
        }

        void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
            const auto & kernels = *math::available_kernels().front();
            size_t       t       = begin + skip_;
            while (t < end) {
                joint_->input("encoder_hidden_states", row_of(hidden_, t, rank_));
                joint_->run();
                const Tensor scores = to_float(*joint_->value("token_logits")), steps = to_float(*joint_->value("duration_logits"));
                if (steps.count() != model_.durations_.size()) throw Error("the model does not return a score for each of its durations");
                const auto id       = static_cast<int64_t>(kernels.argmax(scores.as<float>(), scores.count()));
                size_t     duration = model_.durations_[kernels.argmax(steps.as<float>(), steps.count())];
                if (id == model_.blank_) {
                    duration = std::max<size_t>(1, duration);
                } else {
                    tokens.push_back({ id, clock.at(t), clock.at(t + std::max<size_t>(1, duration)) });
                    for (const auto & [past, present] : kStates) decoder_->input(past, decoder_->value(present));
                    predict(id);
                    if (duration == 0 && ++made_ >= model_.most_) duration = 1;
                }
                if (duration > 0) made_ = 0;
                t += duration;
            }
            skip_ = t - end;
        }

    private:
        static constexpr std::pair<const char *, const char *> kStates[] = { { "past_state.h", "present_state.h" }, { "past_state.c", "present_state.c" } };

        void predict(int64_t token) {
            decoder_->input("input_ids", make_value(to_integers(ids_, { 1, 1 }, { token })));
            decoder_->run();
            joint_->input("decoder_hidden_states", decoder_->value("decoder_hidden_states"));
        }

        const ParakeetTdt &      model_;
        std::unique_ptr<Binding> decoder_, joint_;
        DType                    ids_  = DType::undefined;
        size_t                   rank_ = 0;
        Tensor                   hidden_;
        size_t                   skip_ = 0, made_ = 0; // frames that the last token covers of what comes next, and tokens in this frame
    };

    Transducer          graphs_;
    int64_t             blank_ = 0, size_ = 0, layers_ = 1;
    std::vector<size_t> durations_; // in frames
    size_t              most_ = 10;
};

} // namespace

TFCPP_REGISTER(parakeet_tdt) {
    registry.add<AlignedSpeechModel>({
        "parakeet_tdt",
        [](const ModelContext & c) { return c.model_type() == "parakeet_tdt" && has_transducer(c); },
        [](ModelContext & c) { return std::make_unique<ParakeetTdt>(c); },
    });
}

} // namespace transformers
