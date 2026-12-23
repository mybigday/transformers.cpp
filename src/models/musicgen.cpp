#include "core/register.h"
#include "models/common/text_to_audio.h"
#include "models/generation/decoder_cache.h"
#include "models/generation/sampler.h"
#include "utils/json.h"

#include <algorithm>
#include <random>

namespace transformers {

namespace {

// Chooses one code of each codebook at a time, for the codec that makes the waveform of them. Codebook k is k steps late.
class MusicGen final : public TextToAudioModel {
public:
    explicit MusicGen(ModelContext & context)
        : graphs_(context.model({ { "encoder", "text_encoder" }, { "decoder", "decoder_model_merged" }, { "codec", "encodec_decode" } })), decoder_(graphs_->session("decoder")), layout_(decoder_) {
        const auto & decoder = context.config().at("decoder");
        const auto   config  = context.json("generation_config.json");
        codebooks_           = decoder.at("num_codebooks");
        pad_                 = decoder.at("pad_token_id");
        longest_             = decoder.value("max_position_embeddings", size_t(2048));
        sampling_rate_       = context.config().at("audio_encoder").at("sampling_rate");
        defaults_            = GenerationOptions::from_json(config);
        const auto scale     = config.find("guidance_scale");
        guidance_            = scale != config.end() && scale->is_number() ? scale->get<double>() : 1;
        if (decoder.value("audio_channels", 1) != 1) throw Error("models that make stereo sound are not supported");
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & given) override {
        const auto   options  = given.with_defaults(defaults_);
        const double guidance = given.guidance_scale.value_or(guidance_);
        const bool   guided   = guidance > 1;
        const size_t length   = std::min(longest_, options.max_new_tokens ? *options.max_new_tokens + 1 : options.max_length.value_or(1500)); // with the first one
        if (length <= codebooks_ + 1) throw Error("the music needs more than " + std::to_string(codebooks_) + " new tokens");
        const uint64_t seed = options.seed ? *options.seed : std::random_device{}();
        const size_t   rows = codebooks_ * (guided ? 2 : 1);

        // With guidance, the second half is for no text at all
        DecoderCache::State state(graphs_, decoder_, layout_, guided ? 2 : 1, length);
        const Tensor        text = to_float(*graphs_->run("encoder", tokens).at("last_hidden_state"));
        Shape               shape = text.shape();
        shape[0]                  = guided ? 2 : 1;
        Tensor states(DType::f32, shape); // zeros
        std::copy_n(text.as<float>(), text.count(), states.as<float>());
        std::vector<int64_t> mask(static_cast<size_t>(shape[0] * shape[1]), 0);
        std::fill_n(mask.begin(), shape[1], 1);
        state.run->input("encoder_hidden_states", make_value(std::move(states)));
        state.run->input("encoder_attention_mask", make_value(to_integers(DType::i64, { shape[0], shape[1] }, mask)));
        state.run->output("logits", Place::cpu);

        std::vector<generation::Sampler> samplers;
        for (size_t k = 0; k < codebooks_; ++k) samplers.emplace_back(options, seed, k);
        std::vector<std::vector<int64_t>> codes(codebooks_);
        std::vector<int64_t>              ids(rows, pad_);
        for (size_t step = 1; step < length; ++step) {
            state.run->input("input_ids", make_value(to_integers(DType::i64, { static_cast<int64_t>(rows), 1 }, ids)));
            state.run->input("use_cache_branch", make_value(to_integers(DType::boolean, { 1 }, { step > 1 })));
            state.run->run();
            state.advance(1);
            Tensor       logits = to_float(*state.run->value("logits"));
            const size_t size   = logits.count() / rows;
            for (size_t k = 0; k < codebooks_; ++k) {
                int64_t id = pad_;
                if (step > k && step + codebooks_ <= length + k) {
                    float * with = logits.as<float>() + k * size;
                    if (guided) {
                        const float * without = with + codebooks_ * size;
                        for (size_t i = 0; i < size; ++i) with[i] = without[i] + static_cast<float>(guidance) * (with[i] - without[i]);
                    }
                    id = samplers[k].pick(with, size);
                    codes[k].push_back(id);
                }
                for (size_t row = k; row < rows; row += codebooks_) ids[row] = id;
            }
        }
        std::vector<int64_t> all;
        for (const auto & c : codes) all.insert(all.end(), c.begin(), c.end());
        const Shape  codec{ 1, 1, static_cast<int64_t>(codebooks_), static_cast<int64_t>(codes[0].size()) };
        return to_audio(*graphs_->run("codec", { { "audio_codes", make_value(to_integers(DType::i64, codec, all)) } }).at("audio_values"), sampling_rate_);
    }

private:
    std::shared_ptr<Model>  graphs_;
    Session &               decoder_;
    generation::CacheLayout layout_;
    GenerationOptions       defaults_;
    double                  guidance_;
    size_t                  codebooks_, longest_;
    int64_t                 pad_;
    int                     sampling_rate_;
};

} // namespace

TFCPP_REGISTER(musicgen) {
    registry.add<TextToAudioModel>({
        "musicgen",
        [](const ModelContext & c) { return c.has_type({ "musicgen" }) && c.has_graph("encodec_decode"); },
        [](ModelContext & c) { return std::make_unique<MusicGen>(c); },
    });
}

} // namespace transformers
