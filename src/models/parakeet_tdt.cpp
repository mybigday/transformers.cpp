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
    explicit ParakeetTdt(ModelContext & context) : tokenizer_(context.tokenizer()), graphs_(load_transducer(context)) {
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
        return std::make_unique<Search>(*this, options);
    }

private:
    // Long audio is encoded in windows, but decoded as one: the search does not notice where they meet.
    class Search final : public Stream {
    public:
        Search(const ParakeetTdt & model, const AutomaticSpeechRecognition::Options & options)
            : model_(model), graphs_(*model.graphs_.search, {}, 0, { model.layers_, 1, model.size_ }), text_(graphs_.begin(1, model.blank_)) { // the text begins with a blank
            TransducerBeamSearch::Options search;
            search.blank     = model.blank_;
            search.durations = model.durations_;
            search.most      = model.most_;
            if (!options.hotwords.empty()) search.hotwords = make_hotwords(options, *model.tokenizer_);
            beams_ = make_beam_search(options, graphs_, text_, std::move(search));
        }

        size_t encode(const ValueMap & features) override {
            const auto encoded = model_.graphs_.encoder->run("encoder", features);
            const Tensor hidden  = to_float(*encoded.at("last_hidden_state"));
            graphs_.hear(hidden);
            const Tensor length = encoded.at("encoder_lengths")->to_cpu();
            return std::min(static_cast<size_t>(hidden.shape().at(1)), static_cast<size_t>(std::max<int64_t>(0, length.as<int64_t>()[0])));
        }

        void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
            if (beams_) return beams_->decode(begin, end, clock, tokens);
            const auto & kernels = *math::available_kernels().front();
            size_t       t       = begin + skip_;
            while (t < end) {
                graphs_.score(t, *text_, scores_);
                const auto & steps = scores_.durations;
                if (steps.size() != model_.durations_.size()) throw Error("the model does not return a score for each of its durations");
                const auto id       = static_cast<int64_t>(kernels.argmax(scores_.tokens.data(), scores_.tokens.size()));
                size_t     duration = model_.durations_[kernels.argmax(steps.data(), steps.size())];
                if (id == model_.blank_) {
                    duration = std::max<size_t>(1, duration);
                } else {
                    tokens.push_back({ id, clock.at(t), clock.at(t + std::max<size_t>(1, duration)) });
                    text_ = graphs_.after(*text_, id);
                    if (duration == 0 && ++made_ >= model_.most_) duration = 1;
                }
                if (duration > 0) made_ = 0;
                t += duration;
            }
            skip_ = t - end;
        }

        void finish(std::vector<Token> & tokens) override {
            if (beams_) beams_->finish(tokens);
        }

    private:
        const ParakeetTdt &                   model_;
        TransducerSearch                      graphs_;
        TransducerSteps::PredictionPtr        text_;
        TransducerSteps::Scores               scores_;
        std::unique_ptr<TransducerBeamSearch> beams_;            // null: always the most likely token
        size_t                                skip_ = 0, made_ = 0; // frames that the last token covers of what comes next, and tokens in this frame
    };

    std::shared_ptr<const Tokenizer> tokenizer_;
    Transducer                       graphs_;
    int64_t                          blank_ = 0, size_ = 0, layers_ = 1;
    std::vector<size_t>              durations_; // in frames
    size_t                           most_ = 10;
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
