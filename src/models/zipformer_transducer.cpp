#include "models/common/check_speech_options.h"
#include "common/offline_transducer.h"
#include "core/register.h"
#include "math/kernels.h"
#include "transformers/error.h"

#include <algorithm>
#include <thread>

namespace transformers {

namespace {

// A streaming Zipformer of icefall: the encoder hears a chunk at a time and remembers what was before, and the decoder
// sees only the last few tokens.
class Zipformer final : public AlignedSpeechModel {
public:
    explicit Zipformer(ModelContext & context) : tokenizer_(context.tokenizer()), graphs_(load_transducer(context, threads())) {
        const auto & c = context.config();
        try {
            chunk_   = c.at("chunk_size").get<size_t>();
            padding_ = c.value("chunk_padding", size_t(0));
            blank_   = c.value("blank_token_id", int64_t(0));
            context_ = c.value("context_size", size_t(2));
            frames_  = chunk_ / c.at("subsampling_factor").get<size_t>();
            for (const auto & [name, state] : c.at("encoder_states").items()) states_.emplace_back(name, state.at("shape").get<Shape>());
        } catch (const nlohmann::json::exception & e) {
            throw Error(std::string("config.json is not that of a streaming Zipformer: ") + e.what());
        }
        if (frames_ == 0 || context_ == 0 || states_.empty()) throw Error("config.json is not that of a streaming Zipformer");
    }

    bool   remembers() const override { return true; }
    double silence() const override { return 0.5; }

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override {
        check_only_transcribes(options, "zipformer_transducer");
        return std::make_unique<Search>(*this, options);
    }

private:
    // A chunk is less than a second of audio, too little to share among many threads: 16 take 4 times as long as 4.
    static int threads() { return static_cast<int>(std::min(4u, std::max(1u, std::thread::hardware_concurrency()))); }

    class Search final : public Stream, private TransducerSteps {
    public:
        Search(const Zipformer & model, const AutomaticSpeechRecognition::Options & options)
            : model_(model), encoder_(model.graphs_.encoder->session("encoder").bind()), graphs_(*model.graphs_.search, { "y", "decoder_out", "encoder_out", "decoder_out", "logit", "" }), text_(graphs_.begin(model.context_, model.blank_)) {
            for (const auto & [name, shape] : model.states_) {
                encoder_->input(name, make_value(Tensor(model.graphs_.encoder->session("encoder").input_info(name).dtype, shape)));
                encoder_->output("new_" + name, Place::device);
            }
            encoder_->output("encoder_out", Place::cpu);

            TransducerBeamSearch::Options search;
            search.blank = model.blank_;
            if (!options.hotwords.empty()) search.hotwords = make_hotwords(options, *model.tokenizer_);
            beams_ = make_beam_search(options, *this, text_, std::move(search));
        }

        // The encoder runs later, chunk by chunk, so that there is text early.
        size_t encode(const ValueMap & features) override {
            features_ = features.at("input_features")->to_cpu();
            next_     = 0;
            return (static_cast<size_t>(features_.shape().at(1)) + model_.chunk_ - 1) / model_.chunk_ * model_.frames_;
        }

        void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
            if (beams_) return beams_->decode(begin, end, clock, tokens);
            for (size_t t = begin; t < end; ++t) {
                score(t, *text_, scores_);
                const auto id = static_cast<int64_t>(math::available_kernels().front()->argmax(scores_.tokens.data(), scores_.tokens.size()));
                if (id == model_.blank_) continue;
                tokens.push_back({ id, clock.at(t), clock.at(t + 1) });
                text_ = after(*text_, id);
            }
        }

        void finish(std::vector<Token> & tokens) override {
            if (beams_) beams_->finish(tokens);
        }

    private:
        PredictionPtr after(const Prediction & text, int64_t token) override { return graphs_.after(text, token); }
        void          score(size_t frame, const Prediction & text, Scores & out) override {
            while (next_ <= frame / model_.frames_) encode_chunk(next_++);
            graphs_.score(frame % model_.frames_, text, out);
        }

        void encode_chunk(size_t index) {
            const auto   rows = static_cast<size_t>(features_.shape()[1]), size = static_cast<size_t>(features_.shape()[2]);
            const size_t start = index * model_.chunk_, width = model_.chunk_ + model_.padding_, used = std::min(width, rows - start);
            Tensor       x = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(width), static_cast<int64_t>(size) });
            std::copy_n(features_.as<float>() + start * size, used * size, x.as<float>());
            for (size_t i = used; i < width; ++i) std::copy_n(features_.as<float>() + (rows - 1) * size, size, x.as<float>() + i * size); // the audio ends in silence
            encoder_->input("x", make_value(std::move(x)));
            encoder_->run();
            const Tensor hidden = to_float(*encoder_->value("encoder_out"));
            if (hidden.shape().size() != 3 || hidden.shape()[1] != static_cast<int64_t>(model_.frames_)) throw Error("the encoder does not return chunk_size / subsampling_factor frames");
            graphs_.hear(hidden);
            for (const auto & [name, shape] : model_.states_) encoder_->input(name, encoder_->value("new_" + name));
        }

        const Zipformer &                     model_;
        std::unique_ptr<Binding>              encoder_;
        TransducerSearch                      graphs_;
        PredictionPtr                         text_;
        Scores                                scores_;
        std::unique_ptr<TransducerBeamSearch> beams_; // null: always the most likely token
        Tensor                                features_;
        size_t                                next_ = 0; // chunk
    };

    std::shared_ptr<const Tokenizer>           tokenizer_;
    Transducer                                 graphs_;
    size_t                                     chunk_ = 0, padding_ = 0, frames_ = 0, context_ = 2; // frames of the features, those that the encoder makes of a chunk, tokens
    int64_t                                    blank_ = 0;
    std::vector<std::pair<std::string, Shape>> states_;
};

} // namespace

TFCPP_REGISTER(zipformer_transducer) {
    registry.add<AlignedSpeechModel>({
        "zipformer_transducer",
        [](const ModelContext & c) { return c.model_type() == "zipformer_transducer" && has_transducer(c); },
        [](ModelContext & c) -> std::unique_ptr<AlignedSpeechModel> {
            // Only a streaming encoder has states that it takes from one chunk to the next.
            if (c.config().contains("encoder_states")) return std::make_unique<Zipformer>(c);
            return std::make_unique<OfflineTransducer>(c);
        },
    });
}

} // namespace transformers
