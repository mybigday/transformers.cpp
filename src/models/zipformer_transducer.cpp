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
    explicit Zipformer(ModelContext & context) : graphs_(load_transducer(context, threads())) {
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
        return std::make_unique<Search>(*this);
    }

private:
    // A chunk is less than a second of audio, too little to share among many threads: 16 take 4 times as long as 4.
    static int threads() { return static_cast<int>(std::min(4u, std::max(1u, std::thread::hardware_concurrency()))); }

    class Search final : public Stream {
    public:
        explicit Search(const Zipformer & model)
            : model_(model), encoder_(model.graphs_.encoder->session("encoder").bind()), decoder_(model.graphs_.search->session("decoder").bind()), joint_(model.graphs_.search->session("joint").bind()),
              ids_(model.graphs_.search->session("decoder").input_info("y").dtype), rank_(model.graphs_.search->session("joint").input_info("encoder_out").shape.size()), before_(model.context_, model.blank_) {
            for (const auto & [name, shape] : model.states_) {
                encoder_->input(name, make_value(Tensor(model.graphs_.encoder->session("encoder").input_info(name).dtype, shape)));
                encoder_->output("new_" + name, Place::device);
            }
            encoder_->output("encoder_out", Place::cpu);
            decoder_->output("decoder_out", Place::device);
            joint_->output("logit", Place::cpu);
            predict();
        }

        // The encoder runs later, chunk by chunk, so that there is text early.
        size_t encode(const ValueMap & features) override {
            features_ = features.at("input_features")->to_cpu();
            next_     = 0;
            return (static_cast<size_t>(features_.shape().at(1)) + model_.chunk_ - 1) / model_.chunk_ * model_.frames_;
        }

        void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
            for (size_t t = begin; t < end; ++t) {
                while (next_ <= t / model_.frames_) encode_chunk(next_++);
                joint_->input("encoder_out", row_of(hidden_, t % model_.frames_, rank_));
                joint_->run();
                const Tensor scores = to_float(*joint_->value("logit"));
                const auto   id     = static_cast<int64_t>(math::available_kernels().front()->argmax(scores.as<float>(), scores.count()));
                if (id == model_.blank_) continue;
                tokens.push_back({ id, clock.at(t), clock.at(t + 1) });
                before_.erase(before_.begin());
                before_.push_back(id);
                predict();
            }
        }

    private:
        void encode_chunk(size_t index) {
            const auto   rows = static_cast<size_t>(features_.shape()[1]), size = static_cast<size_t>(features_.shape()[2]);
            const size_t start = index * model_.chunk_, width = model_.chunk_ + model_.padding_, used = std::min(width, rows - start);
            Tensor       x = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(width), static_cast<int64_t>(size) });
            std::copy_n(features_.as<float>() + start * size, used * size, x.as<float>());
            for (size_t i = used; i < width; ++i) std::copy_n(features_.as<float>() + (rows - 1) * size, size, x.as<float>() + i * size); // the audio ends in silence
            encoder_->input("x", make_value(std::move(x)));
            encoder_->run();
            hidden_ = to_float(*encoder_->value("encoder_out"));
            if (hidden_.shape().size() != 3 || hidden_.shape()[1] != static_cast<int64_t>(model_.frames_)) throw Error("the encoder does not return chunk_size / subsampling_factor frames");
            for (const auto & [name, shape] : model_.states_) encoder_->input(name, encoder_->value("new_" + name));
        }

        void predict() {
            decoder_->input("y", make_value(to_integers(ids_, { 1, static_cast<int64_t>(before_.size()) }, before_)));
            decoder_->run();
            joint_->input("decoder_out", decoder_->value("decoder_out"));
        }

        const Zipformer &        model_;
        std::unique_ptr<Binding> encoder_, decoder_, joint_;
        DType                    ids_;
        size_t                   rank_;
        std::vector<int64_t>     before_;
        Tensor                   features_, hidden_; // of the audio, and of the last chunk
        size_t                   next_ = 0;          // chunk
    };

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
