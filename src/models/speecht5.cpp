#include "core/register.h"
#include "models/common/text_to_audio.h"
#include "models/generation/decoder_cache.h"

#include <algorithm>

namespace transformers {

namespace {

// A decoder whose steps make frames of a spectrogram, and say when it ends.
class SpeechT5 final : public TextToAudioModel {
public:
    explicit SpeechT5(ModelContext & context)
        : graphs_(context.model({ { "encoder", "encoder_model" }, { "decoder", "decoder_model_merged" }, { "vocoder", "decoder_postnet_and_vocoder" } })), decoder_(graphs_->session("decoder")), layout_(decoder_),
          mels_(context.config().value("num_mel_bins", 80)), reduction_(context.config().value("reduction_factor", 2)), sampling_rate_(context.json("preprocessor_config.json").value("sampling_rate", 16000)) {}

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & options) override {
        const ValuePtr voice   = speaker_embeddings(options, { 1, -1 });
        const ValueMap encoded = graphs_->run("encoder", tokens);
        const ValuePtr states  = encoded.at("encoder_outputs");
        // As transformers: at most 20 frames for each letter
        const auto most = static_cast<size_t>(states->shape()[1] * 20 / reduction_);

        DecoderCache::State state(graphs_, decoder_, layout_, 1, most);
        state.run->input("speaker_embeddings", voice);
        state.run->input("encoder_hidden_states", states);
        state.run->input("encoder_attention_mask", encoded.at("encoder_attention_mask"));
        state.run->input("output_sequence", make_value(Tensor(DType::f32, { 1, 1, mels_ })));
        for (const char * name : { "output_sequence_out", "spectrum", "prob" }) state.run->output(name, Place::cpu);
        std::vector<float> spectrogram;
        for (size_t i = 0; i < most; ++i) {
            state.run->input("use_cache_branch", make_value(to_integers(DType::boolean, { 1 }, { i > 0 })));
            state.run->run();
            state.advance(1);
            state.run->input("output_sequence", state.run->value("output_sequence_out"));
            const Tensor frames = to_float(*state.run->value("spectrum")), ends = to_float(*state.run->value("prob"));
            spectrogram.insert(spectrogram.end(), frames.as<float>(), frames.as<float>() + frames.count());
            if (std::any_of(ends.as<float>(), ends.as<float>() + ends.count(), [](float p) { return p >= 0.5f; })) break;
        }
        const Shape shape{ static_cast<int64_t>(spectrogram.size()) / mels_, mels_ };
        return to_audio(*graphs_->run("vocoder", { { "spectrogram", make_value(Tensor::from(DType::f32, shape, spectrogram)) } }).at("waveform"), sampling_rate_);
    }

private:
    std::shared_ptr<Model>  graphs_;
    Session &               decoder_;
    generation::CacheLayout layout_;
    int64_t                 mels_, reduction_;
    int                     sampling_rate_;
};

} // namespace

TFCPP_REGISTER(speecht5) {
    registry.add<TextToAudioModel>({
        "speecht5",
        [](const ModelContext & c) { return c.has_type({ "speecht5" }) && c.has_architecture("ForTextToSpeech") && c.has_graph("decoder_postnet_and_vocoder"); },
        [](ModelContext & c) { return std::make_unique<SpeechT5>(c); },
    });
}

} // namespace transformers
