#include "core/register.h"
#include "math/random.h"
#include "models/common/text_to_audio.h"

#include <cmath>
#include <random>

namespace transformers {

namespace {

// Says how long the speech is, makes it of noise in a few steps, and turns the result into a waveform.
class Supertonic final : public TextToAudioModel {
public:
    explicit Supertonic(ModelContext & context)
        : graphs_(context.model({ { "encoder", "text_encoder" }, { "denoiser", "latent_denoiser" }, { "decoder", "voice_decoder" } })), sampling_rate_(context.config().at("sampling_rate")),
          style_(context.config().at("style_dim")), channels_(context.config().at("latent_dim").get<int64_t>() * context.config().at("chunk_compress_factor").get<int64_t>()),
          samples_(context.config().at("base_chunk_size").get<int64_t>() * context.config().at("chunk_compress_factor").get<int64_t>()) {}

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & options) override {
        const double speed = options.speed.value_or(1.05);
        if (!(speed > 0) || options.num_inference_steps == 0) throw Error("speed and num_inference_steps must be more than 0");
        ValueMap values        = tokens;
        values["style"]        = speaker_embeddings(options, { 1, -1, style_ });
        const ValueMap encoded = graphs_->run("encoder", values);
        const double   samples = static_cast<double>(to_float(*encoded.at("durations")).as<float>()[0]) / speed * sampling_rate_;
        const auto     length  = static_cast<int64_t>(std::ceil(samples / static_cast<double>(samples_)));
        if (length <= 0) return { {}, sampling_rate_ };

        const Shape shape{ 1, channels_, length };
        Tensor      noise = Tensor::uninitialized(DType::f32, shape);
        math::Random(options.seed ? *options.seed : std::random_device{}(), 0).normal(noise.as<float>(), noise.count());
        const auto number = [](size_t x) { return make_value(Tensor::from(DType::f32, { 1 }, std::vector<float>{ static_cast<float>(x) })); };
        values["encoder_outputs"]     = encoded.at("last_hidden_state");
        values["latent_mask"]         = make_value(to_integers(DType::i64, { 1, length }, std::vector<int64_t>(static_cast<size_t>(length), 1)));
        values["num_inference_steps"] = number(options.num_inference_steps);
        values["noisy_latents"]       = make_value(std::move(noise));
        for (size_t step = 0; step < options.num_inference_steps; ++step) {
            values["timestep"]      = number(step);
            values["noisy_latents"] = graphs_->run("denoiser", values).at("denoised_latents");
        }
        Audio out = to_audio(*graphs_->run("decoder", { { "latents", values.at("noisy_latents") } }).at("waveform"), sampling_rate_);
        out.samples.resize(std::min(out.samples.size(), static_cast<size_t>(std::ceil(samples))));
        return out;
    }

private:
    std::shared_ptr<Model> graphs_;
    int                    sampling_rate_;
    int64_t                style_, channels_, samples_; // samples: of each latent
};

} // namespace

TFCPP_REGISTER(supertonic) {
    registry.add<TextToAudioModel>({
        "supertonic",
        [](const ModelContext & c) { return c.has_type({ "supertonic" }) && c.has_graph("latent_denoiser"); },
        [](ModelContext & c) { return std::make_unique<Supertonic>(c); },
    });
}

} // namespace transformers
