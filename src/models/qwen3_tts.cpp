#include "core/register.h"
#include "math/mel_spectrogram.h"
#include "models/common/text_to_audio.h"
#include "models/generation/decoder_cache.h"
#include "models/generation/logits_processors.h"
#include "models/generation/sampler.h"
#include "transformers/voices.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>

namespace transformers {

namespace {

using Ids = std::vector<int64_t>;

// Qwen3-TTS. A decoder, the talker, chooses the first code of each frame, and a small one, the code predictor, the others, which it
// reads one after the other. The sum of what all codes of a frame stand for is what the talker reads next.
// The graphs have one vocabulary for all codebooks: that of the talker, and then the codes of each of the others.
//
// The graphs, which Optimum exports with custom_onnx_configs from the model in the format of transformers:
//   embed_tokens          input_ids -> inputs_embeds, after the projection
//   embed_codes           input_ids [batch, frames, codes] -> inputs_embeds, the sum of the codes
//   decoder_model_merged  inputs_embeds, attention_mask, position_ids, past_key_values.* -> logits, hidden_states, present.*
//   code_predictor        the same -> logits of codebooks 2 to 16, present.*
//   speaker_encoder       input_features -> speaker_embeddings
//   codec_decode          audio_codes -> audio_values
class Qwen3TTS final : public TextToAudioModel {
public:
    explicit Qwen3TTS(ModelContext & context)
        : graphs_(context.model({ { "embed", "embed_tokens" }, { "embed_codes", "embed_codes" }, { "decoder", "decoder_model_merged" }, { "predictor", "code_predictor" }, { "speaker", "speaker_encoder" }, { "codec", "codec_decode" } })),
          talker_(graphs_->session("decoder")), predictor_(graphs_->session("predictor")), talker_layout_(talker_), predictor_layout_(predictor_) {
        const auto & config = context.config();
        const auto   layout = context.json("processor_config.json");
        if (!config.contains("speaker_encoder_config") || config["speaker_encoder_config"].is_null()) throw Error("of Qwen3-TTS, only the base models are supported, which speak like a recording");
        const auto id = [&](const char * key) { return layout.at(key).get<int64_t>(); };
        text_pad_    = config.at("audio_pad_token_id");
        begin_       = id("codec_bos_token_id");
        end_         = id("codec_eos_token_id");
        pad_         = id("codec_pad_token_id");
        think_       = id("codec_think_token_id");
        no_think_    = id("codec_nothink_token_id");
        think_begin_ = id("codec_think_bos_token_id");
        think_end_   = id("codec_think_eos_token_id");
        languages_   = layout.at("language_ids").get<std::map<std::string, int64_t>>();
        first_       = config.at("text_config").at("vocab_size");
        longest_     = config.at("text_config").value("max_position_embeddings", size_t(32768));
        codebooks_   = config.at("num_code_groups");
        codes_       = config.at("code_predictor_config").at("vocab_size");
        if (codebooks_ < 2 || codes_ < 1 || end_ < 0 || static_cast<size_t>(end_) >= first_ || codes_ > first_) throw Error("config.json has impossible numbers of codes");
        make_mel(layout.at("feature_extractor"));

        auto generation = context.json("generation_config.json");
        defaults_       = GenerationOptions::from_json(generation);
        for (const char * key : { "temperature", "top_k", "top_p" }) {
            if (const auto it = generation.find(std::string("subtalker_") + key); it != generation.end()) generation[key] = *it;
        }
        if (const auto it = generation.find("subtalker_dosample"); it != generation.end()) generation["do_sample"] = *it;
        predictor_defaults_ = GenerationOptions::from_json(generation);
    }

    // The language can stand before the text: "[zh] 你好。" Else the model finds out by itself.
    ValueMap encode(const Tokenizer & tokenizer, const std::string & given, const TextToAudio::Options & options) const override {
        std::string  text     = trim(prompt(given, options).text);
        int64_t      language = -1;
        const size_t close    = text.find(']');
        if (!text.empty() && text[0] == '[' && close != std::string::npos) {
            const std::string name = lowercase_ascii(text.substr(1, close - 1));
            const auto        code = kLanguages.find(name);
            const auto        it   = languages_.find(code != kLanguages.end() ? code->second : name);
            if (it != languages_.end()) {
                language = it->second;
                text     = trim(text.substr(close + 1));
            }
        }
        if (text.empty()) throw Error("there is no text to speak");
        EncodeOptions plain;
        plain.add_special_tokens = false;
        const auto ids = [&](const std::string & x) {
            const Ids out = tokenizer.encode(x, std::nullopt, plain).ids;
            return row(out);
        };
        return { { "input_ids", ids(text + "<tts_text_eod>") }, { "role_ids", ids("<|im_start|>assistant\n") }, { "begin_ids", ids("<tts_text_bos>") }, { "language", row({ language }) } };
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & given) override {
        const auto     options = given.with_defaults(defaults_);
        const uint64_t seed    = options.seed ? *options.seed : std::random_device{}();
        const Tensor   prompt  = prompt_of(tokens, voice_of(given));
        const auto     length  = static_cast<size_t>(prompt.shape()[1]);
        const Tensor   text    = embed(*tokens.at("input_ids")), pad = embed(*row({ text_pad_ }));
        const auto     letters = static_cast<size_t>(text.shape()[1]);
        // Without a limit it ends by itself, but for the times when it babbles on
        size_t limit = given.max_new_tokens ? *given.max_new_tokens : std::min<size_t>(options.max_new_tokens.value_or(8192), 64 + letters * 24);
        if (!given.max_new_tokens && given.max_length) limit = *given.max_length > length ? *given.max_length - length : 0;
        limit = std::min(limit, longest_ > length ? longest_ - length : 0);
        if (!limit) throw Error("max_new_tokens or max_length leaves no room for the speech");
        const auto processors = generation::make_processors(options, { {}, { end_ }, nullptr }, limit);
        generation::Sampler sampler(options, seed, 0), others(given.with_defaults(predictor_defaults_), seed, 1);

        const int64_t       size = prompt.shape()[2];
        DecoderCache::State state(graphs_, talker_, talker_layout_, 1, length + limit);
        state.run->output("logits", Place::cpu);
        state.run->output("hidden_states", Place::cpu);
        ValuePtr next = make_value(prompt);
        Ids      chosen, frames; // the first codes, and all
        while (chosen.size() < limit) {
            const auto step = static_cast<size_t>(next->shape()[1]), total = state.length + step;
            Ids        places(step);
            for (size_t i = 0; i < places.size(); ++i) places[i] = static_cast<int64_t>(state.length + i);
            state.run->input("inputs_embeds", next);
            state.run->input("position_ids", row(places));
            state.run->input("attention_mask", row(Ids(total, 1)));
            state.run->run();
            state.advance(step);
            Tensor  logits = to_float(*state.run->value("logits"));
            float * last   = logits.as<float>() + logits.count() - first_;
            for (size_t i = codes_; i < first_; ++i) { // what is no code of sound
                if (static_cast<int64_t>(i) != end_) last[i] = -INFINITY;
            }
            for (const auto & process : processors) process->process(chosen, last, first_);
            const int64_t code = sampler.pick(last, first_);
            if (code == end_) break;
            chosen.push_back(code);

            const Tensor hidden = to_float(*state.run->value("hidden_states"));
            const Ids    frame  = predict(hidden.as<float>() + hidden.count() - static_cast<size_t>(size), size, code, others);
            frames.insert(frames.end(), frame.begin(), frame.end());
            Tensor sum = to_float(*embed_codes(frame, static_cast<int64_t>(codebooks_)));
            // The next token of the text, of which the prompt has the first one. After the text there is a filler.
            const float * more = chosen.size() < letters ? text.as<float>() + chosen.size() * static_cast<size_t>(size) : pad.as<float>();
            for (size_t i = 0; i < sum.count(); ++i) sum.as<float>()[i] += more[i];
            next = make_value(std::move(sum));
        }
        return decode(frames);
    }

    int      speaker_sampling_rate() const override { return kRate; }
    ValueMap encode_speaker(const Audio & audio) override {
        const size_t n = audio.samples.size() + 2 * before_;
        if (n < window_ || audio.samples.size() <= before_) throw Error("the audio is too short");
        const size_t frames = (n - window_) / hop_ + 1;
        Tensor       mel    = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(frames), static_cast<int64_t>(mels_) });
        (*mel_)(audio.samples.data(), audio.samples.size(), audio.samples.size(), frames, mel.as<float>());
        mel_->kernels().log(mel.as<float>(), mel.count(), 1e-5f, 1);
        const Tensor voice = to_float(*graphs_->run("speaker", { { "input_features", make_value(std::move(mel)) } }).at(kVoice));
        return { { kVoice, make_value(voice) } };
    }

private:
    static constexpr int          kRate = 24000;
    static constexpr const char * kVoice = "speaker_embeddings";
    static constexpr size_t       kFrame = 1920;                  // samples of a frame
    static constexpr size_t       kPart = 300, kBefore = 25;      // frames that the codec gets at once, and those before that it hears again

    inline static const std::map<std::string, std::string> kLanguages{ { "zh", "chinese" }, { "en", "english" }, { "de", "german" }, { "it", "italian" }, { "pt", "portuguese" },
                                                                       { "es", "spanish" }, { "ja", "japanese" }, { "ko", "korean" }, { "fr", "french" }, { "ru", "russian" } };

    static ValuePtr row(const Ids & ids) { return make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(ids.size()) }, ids)); }

    Tensor   embed(const Value & ids) const { return to_float(*graphs_->run("embed", { { "input_ids", make_value(ids.to_cpu()) } }).at("inputs_embeds")); }
    ValuePtr embed_codes(const Ids & codes, int64_t of_a_frame) const { // [1, frames, size]
        const Shape shape{ 1, static_cast<int64_t>(codes.size()) / of_a_frame, of_a_frame };
        return graphs_->run("embed_codes", { { "input_ids", make_value(to_integers(DType::i64, shape, codes)) } }).at("inputs_embeds");
    }

    void make_mel(const nlohmann::json & c) {
        const int fft = c.value("n_fft", 1024), hop = c.value("hop_length", 256), mels = c.value("feature_size", 128), rate = c.value("sampling_rate", kRate);
        if (rate != kRate || c.value("win_length", fft) != fft || hop < 1 || fft <= hop || mels < 1) throw Error("invalid configuration of Qwen3TTSFeatureExtractor");
        math::SpectrogramOptions options;
        options.window    = math::hann_window(fft);
        options.hop       = hop_    = static_cast<size_t>(hop);
        options.before    = before_ = static_cast<size_t>(fft - hop) / 2;
        options.magnitude = options.by_frame = true;
        options.filters   = math::mel_filter_bank(fft / 2 + 1, mels, c.value("fmin", 0.0), c.value("fmax", rate / 2.0), rate);
        window_           = static_cast<size_t>(fft);
        mels_             = static_cast<size_t>(mels);
        mel_              = std::make_unique<math::MelSpectrogram>(options);
    }

    // The text and the codes run side by side, and are added: the role; what the language and voice are, for which the text waits; and
    // the first token of the text with the begin of the codes. The model reads the rest of the text while it speaks.
    Tensor prompt_of(const ValueMap & tokens, const Tensor & voice) const {
        const Tensor  text = tokens.at("input_ids")->to_cpu(), role = tokens.at("role_ids")->to_cpu(), begin = tokens.at("begin_ids")->to_cpu();
        if (begin.count() != 1) throw Error("the tokenizer does not know <tts_text_bos>");
        const int64_t language = tokens.at("language")->to_cpu().as<int64_t>()[0];
        Ids           above(role.as<int64_t>(), role.as<int64_t>() + role.count()), below;
        if (language < 0) below = { no_think_, think_begin_, think_end_ };
        else below = { think_, think_begin_, language, think_end_ };
        const size_t at = below.size(), roles = above.size(); // of the voice
        above.insert(above.end(), at + 1, text_pad_);
        above.insert(above.end(), { begin.as<int64_t>()[0], text.as<int64_t>()[0] });
        below.insert(below.end(), { pad_, pad_, begin_ });

        Tensor       out   = embed(*row(above));
        const Tensor codes = to_float(*embed_codes(below, 1));
        const auto   size  = static_cast<size_t>(out.shape()[2]);
        if (codes.count() != below.size() * size) throw Error("the embeddings of text and codes have different sizes");
        if (voice.count() != size) throw Error("the speaker is for a model of another size");
        float * to = out.as<float>() + roles * size;
        for (size_t i = 0; i < codes.count(); ++i) to[i] += i / size == at ? voice.as<float>()[i % size] : codes.as<float>()[i];
        return out;
    }

    // All codes of a frame, in the vocabulary of all codebooks
    Ids predict(const float * hidden, int64_t size, int64_t code, generation::Sampler & sampler) const {
        DecoderCache::State state(graphs_, predictor_, predictor_layout_, 1, codebooks_);
        state.run->output("logits", Place::cpu);
        Ids    out{ code };
        Tensor begin = Tensor::uninitialized(DType::f32, { 1, 2, size });
        std::copy_n(hidden, size, begin.as<float>());
        std::copy_n(to_float(*embed_codes(out, 1)).as<float>(), size, begin.as<float>() + size);
        ValuePtr next = make_value(std::move(begin));
        while (true) {
            const auto step = static_cast<size_t>(next->shape()[1]);
            state.run->input("inputs_embeds", next);
            Ids places(step);
            for (size_t i = 0; i < step; ++i) places[i] = static_cast<int64_t>(state.length + i);
            state.run->input("attention_mask", row(Ids(state.length + step, 1)));
            state.run->input("position_ids", row(places));
            state.run->run();
            state.advance(step);
            Tensor       logits = to_float(*state.run->value("logits"));
            const size_t book   = out.size() - 1; // of those after the first
            if (logits.count() != (codebooks_ - 1) * codes_) throw Error("the code predictor has another number of codes than config.json says");
            out.push_back(static_cast<int64_t>(first_ + book * codes_) + sampler.pick(logits.as<float>() + book * codes_, codes_));
            if (out.size() == codebooks_) return out;
            next = embed_codes({ out.back() }, 1);
        }
    }

    Audio decode(Ids codes) const {
        for (size_t i = 0; i < codes.size(); ++i) {
            if (const size_t book = i % codebooks_) codes[i] -= static_cast<int64_t>(first_ + (book - 1) * codes_);
        }
        Audio        out{ {}, kRate };
        const size_t frames = codes.size() / codebooks_;
        for (size_t at = 0; at < frames; at += kPart) {
            const size_t start = at - std::min(at, kBefore), end = std::min(frames, at + kPart);
            const auto   place = [&](size_t frame) { return codes.begin() + static_cast<std::ptrdiff_t>(frame * codebooks_); };
            const Shape  shape{ 1, static_cast<int64_t>(end - start), static_cast<int64_t>(codebooks_) };
            const Audio  part = to_audio(*graphs_->run("codec", { { "audio_codes", make_value(to_integers(DType::i64, shape, Ids(place(start), place(end)))) } }).at("audio_values"), kRate);
            if (part.samples.size() != (end - start) * kFrame) throw Error("the codec returned another number of samples than expected");
            out.samples.insert(out.samples.end(), part.samples.begin() + static_cast<std::ptrdiff_t>((at - start) * kFrame), part.samples.end());
        }
        return out;
    }

    // Kept for the next call with the same recording
    Tensor voice_of(const TextToAudio::Options & options) {
        if (options.prepared_speaker) {
            const auto & values = options.prepared_speaker->values();
            const auto   it     = values.find(kVoice);
            if (it == values.end() || it->second.dtype() != DType::f32) throw Error("the speaker is not for this model");
            return it->second;
        }
        if (!options.speaker_audio || options.speaker_audio->samples.empty()) throw Error("the model needs a voice: set speaker_audio or prepared_speaker");
        const Audio & audio = *options.speaker_audio;
        if (audio.sampling_rate != kRate) throw Error("speaker_audio must have " + std::to_string(kRate) + " samples per second, not " + std::to_string(audio.sampling_rate));
        if (!voice_.count() || heard_ != audio.samples) {
            voice_ = encode_speaker(audio).at(kVoice)->to_cpu();
            heard_ = audio.samples;
        }
        return voice_;
    }

    std::shared_ptr<Model>         graphs_;
    Session &                      talker_, &predictor_;
    generation::CacheLayout        talker_layout_, predictor_layout_;
    GenerationOptions              defaults_, predictor_defaults_;
    std::map<std::string, int64_t> languages_;
    int64_t                        text_pad_, begin_, end_, pad_, think_, no_think_, think_begin_, think_end_;
    size_t                         first_, codebooks_, codes_, longest_; // `first_`: the vocabulary of the talker
    std::unique_ptr<math::MelSpectrogram> mel_; // for the voice
    size_t                         hop_, before_, window_, mels_;
    std::vector<float>             heard_;
    Tensor                         voice_;
};

} // namespace

TFCPP_REGISTER(qwen3_tts) {
    registry.add<TextToAudioModel>({
        "qwen3_tts",
        [](const ModelContext & c) { return c.has_type({ "qwen3_tts" }) && c.has_graph("code_predictor"); },
        [](ModelContext & c) { return std::make_unique<Qwen3TTS>(c); },
    });
}

} // namespace transformers
