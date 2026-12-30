#include "core/register.h"
#include "models/common/text_to_audio.h"
#include "models/generation/decoder_cache.h"
#include "models/generation/logits_processors.h"
#include "models/generation/sampler.h"
#include "transformers/voices.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace transformers {

namespace {

using Ids = std::vector<int64_t>;

// Long texts are spoken in parts of up to 50 tokens, as the model was made for. They end where a sentence does, or else a clause.
class Parts {
public:
    static constexpr size_t kMost = 50; // tokens

    Parts(std::string_view text, std::function<size_t(const std::string &)> count) : count_(std::move(count)) {
        for (const char32_t c : unicode::decode(text)) {
            const char32_t now = unicode::is_whitespace(c) ? U' ' : c;
            if (now != U' ' || (!text_.empty() && text_.back() != U' ')) text_ += now;
        }
        if (!text_.empty() && text_.back() == U' ') text_.pop_back();
    }

    std::vector<std::string> split() {
        if (text_.empty() || fits(0, text_.size())) return {};
        if (text_[0] >= U'a' && text_[0] <= U'z') text_[0] -= 32;
        const bool east = std::any_of(text_.begin(), text_.end(), is_east_asian);
        if (east ? !is_one_of(text_.back(), kEnds) : unicode::is_word(text_.back())) text_ += east ? U'。' : U'.';

        std::vector<size_t> ends;
        cut(0, text_.size(), kEnds, [&](size_t from, size_t to) {
            if (fits(from, to)) return ends.push_back(to);
            cut(from, to, kPauses, [&](size_t at, size_t end) {
                while (!fits(at, end)) ends.push_back(at = longest(at, end));
                ends.push_back(end);
            });
        });
        // As many as fit together
        std::vector<std::string> out;
        for (size_t i = 0, from = 0; i < ends.size(); ++i) {
            if (i + 1 < ends.size() && fits(from, ends[i + 1])) continue;
            if (std::string part = piece(from, ends[i]); !part.empty()) out.push_back(std::move(part));
            from = ends[i];
        }
        return out;
    }

private:
    static constexpr std::u32string_view kEnds = U".!?。！？；;", kPauses = U",，、；;：:", kClosing = U"\"'”’)]}）】》」』";

    static bool is_one_of(char32_t c, std::u32string_view list) { return list.find(c) != list.npos; }
    static bool is_east_asian(char32_t c) { return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x3040 && c <= 0x30ff) || (c >= 0xac00 && c <= 0xd7af); }

    std::string piece(size_t from, size_t to) const {
        std::string out;
        for (size_t i = from; i < to; ++i) unicode::append(out, text_[i]);
        return trim(out);
    }
    bool fits(size_t from, size_t to) const { return count_(piece(from, to)) <= kMost; }

    template <class F> void cut(size_t from, size_t to, std::u32string_view marks, F && take) const {
        for (size_t i = from; i < to; ++i) {
            // "3.5", "10:30" and "example.com" stay as they are
            if (!is_one_of(text_[i], marks) || (text_[i] < 0x80 && i + 1 < to && unicode::is_word(text_[i + 1]))) continue;
            while (i + 1 < to && is_one_of(text_[i + 1], kClosing)) ++i;
            take(from, i + 1);
            from = i + 1;
        }
        if (from < to) take(from, to);
    }

    // Where to cut a text without such marks: after a space, if one of the last characters is one
    size_t longest(size_t from, size_t to) const {
        size_t low = from + 1, high = to;
        while (low + 1 < high) {
            const size_t middle = (low + high) / 2;
            (fits(from, middle) ? low : high) = middle;
        }
        for (size_t i = low; i > from + 1 && i + 24 > low; --i) {
            if (text_[i - 1] == U' ') return i;
        }
        return low;
    }

    unicode::Text                              text_;
    std::function<size_t(const std::string &)> count_;
};

// MOSS-TTS-Nano. A decoder reads the text and then writes one frame of sound after the other: what it says of a frame goes to a small
// one, the code predictor, which first says whether there is a frame at all, and then chooses its codes, one of each codebook.
// The graphs have one vocabulary: that of the text, and then the codes of each codebook. The sum of what all tokens of a step stand
// for is what the decoder reads.
//
// The graphs, which Optimum exports with custom_onnx_configs. With its cache, the codec takes the sound in parts:
//   embed_tokens          input_ids [batch, steps, tokens] -> inputs_embeds, the sum of the tokens of each step
//   decoder_model_merged  inputs_embeds, attention_mask, position_ids, past_key_values.* -> hidden_states of the last step, present.*
//   code_predictor        the same -> logits: to go on, to end, and then the codes of each codebook; present.*
//   codec_encode          input_values [batch, 2, samples], past_key_values.* -> audio_codes, present.*          for voices
//   codec_decode          audio_codes [batch, frames, 16], past_key_values.* -> audio_values [batch, 2, samples], present.*
class MossTTSNano final : public TextToAudioModel {
public:
    explicit MossTTSNano(ModelContext & context)
        : graphs_(context.model({ { "embed", "embed_tokens" }, { "decoder", "decoder_model_merged" }, { "predictor", "code_predictor" }, { "encode", "codec_encode" }, { "decode", "codec_decode" } })),
          decoder_(graphs_->session("decoder")), predictor_(graphs_->session("predictor")), decoder_layout_(decoder_), predictor_layout_(predictor_) {
        const auto & config = context.config();
        const auto   id     = [&](const char * key) { return config.at(key).get<int64_t>(); };
        begin_     = id("im_start_token_id");
        end_       = id("im_end_token_id");
        sound_     = id("audio_start_token_id");
        sound_end_ = id("audio_end_token_id");
        heard_id_  = id("audio_user_slot_token_id");
        spoken_id_ = id("audio_assistant_slot_token_id");
        words_     = id("vocab_size");
        codebooks_ = config.at("n_vq");
        codes_     = config.at("audio_vocab_size");
        longest_   = config.value("max_position_embeddings", size_t(32768));
        if (codebooks_ < 1 || codes_ < 1 || words_ < 1) throw Error("config.json has impossible numbers of codes");
        if (config.value("audio_tokenizer_sample_rate", kRate) != kRate) throw Error("MOSS-TTS-Nano needs a codec with 48000 samples per second");
        for (const auto & size : config.value("audio_codebook_sizes", std::vector<size_t>())) {
            if (size != codes_) throw Error("codebooks of different sizes are not supported");
        }
        defaults_ = GenerationOptions::from_json(context.json("generation_config.json"));
    }

    // The texts around the recording and what is to be spoken. Each is tokenized on its own.
    ValueMap encode(const Tokenizer & tokenizer, const std::string & given, const TextToAudio::Options & options) const override {
        const std::string text = trim(prompt(given, options).text);
        if (text.empty()) throw Error("there is no text to speak");
        EncodeOptions plain;
        plain.add_special_tokens = false;
        const auto ids = [&](const std::string & x) {
            const Ids out = tokenizer.encode(x, std::nullopt, plain).ids;
            return out;
        };
        // Without a voice each part would have another one
        std::vector<std::string> parts;
        if (options.speaker_audio || options.prepared_speaker) parts = Parts(text, [&](const std::string & x) { return ids(x).size(); }).split();
        if (parts.empty()) parts = { text };
        Ids all, lengths, words;
        for (const auto & part : parts) {
            const Ids now = ids(part);
            all.insert(all.end(), now.begin(), now.end());
            lengths.push_back(static_cast<int64_t>(now.size()));
            words.push_back(1 + std::count(part.begin(), part.end(), ' '));
        }

        Ids before{ begin_ }, after = ids("\n- Instruction:\nNone\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\nNone\n- Text:\n"), end = ids("\n</user_inst>");
        const auto add = [&](Ids & to, const std::string & x) {
            const Ids now = ids(x);
            to.insert(to.end(), now.begin(), now.end());
        };
        add(before, "user\n");
        add(before, "<user_inst>\n- Reference(s):\n");
        end.push_back(end_);
        add(end, "\n");
        end.push_back(begin_);
        add(end, "assistant\n");
        end.push_back(sound_);
        return { { "input_ids", row(all) }, { "lengths", row(lengths) }, { "words", row(words) }, { "before_ids", row(before) }, { "none_ids", row(ids("None")) }, { "after_ids", row(after) }, { "end_ids", row(end) } };
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & given) override {
        const auto     options = given.with_defaults(defaults_);
        const uint64_t seed    = options.seed ? *options.seed : std::random_device{}();
        GenerationOptions ends; // whether a frame comes, which has no options of its own
        ends.do_sample = options.do_sample;
        generation::Sampler codes(options, seed, 0), more(ends, seed, 1);

        const auto   of  = [&](const char * name) {
            const Tensor t = tokens.at(name)->to_cpu();
            return Ids(t.as<int64_t>(), t.as<int64_t>() + t.count());
        };
        const Tensor * voice = voice_of(given);
        Ids          before = of("before_ids"), after = of("after_ids");
        if (voice) {
            before.push_back(sound_);
            after.insert(after.begin(), sound_end_);
        } else {
            const Ids none = of("none_ids");
            before.insert(before.end(), none.begin(), none.end());
        }
        const Ids text = of("input_ids"), end = of("end_ids"), lengths = of("lengths"), words = of("words");
        Audio     out{ {}, kRate };
        auto      at = text.begin();
        for (size_t i = 0; i < lengths.size(); ++i) {
            Ids rest = after;
            rest.insert(rest.end(), at, at + lengths[i]);
            rest.insert(rest.end(), end.begin(), end.end());
            at += lengths[i];
            std::vector<Tensor> prompt;
            prompt.push_back(embed(before, 1));
            if (voice) prompt.push_back(embed(rows_of(*voice), 1 + codebooks_));
            prompt.push_back(embed(rest, 1));
            speak(join(prompt), options, given, codes, more, out.samples);
            if (i + 1 < lengths.size()) out.samples.resize(out.samples.size() + static_cast<size_t>(kRate * (words[i] <= 4 ? 0.40 : 0.24)));
        }
        return out;
    }

    int      speaker_sampling_rate() const override { return kRate; }
    ValueMap encode_speaker(const Audio & audio) override {
        if (audio.samples.empty()) throw Error("the audio is too short");
        const size_t frames = (audio.samples.size() + kFrame - 1) / kFrame;
        Stream       codec(*graphs_, "encode");
        Ids          codes;
        for (size_t at = 0; at < frames; at += kPart) {
            const size_t count = std::min(kPart, frames - at) * kFrame, from = at * kFrame, there = std::min(count, audio.samples.size() - from);
            Tensor       both(DType::f32, { 1, 2, static_cast<int64_t>(count) }); // the same on both sides, with silence at the end
            for (size_t side = 0; side < 2; ++side) std::copy_n(audio.samples.data() + from, there, both.as<float>() + side * count);
            const Tensor part = codec.run("input_values", make_value(std::move(both)), "audio_codes")->to_cpu();
            if (part.dtype() != DType::i64 || part.count() != count / kFrame * codebooks_) throw Error("the codec returned another number of codes than expected");
            codes.insert(codes.end(), part.as<int64_t>(), part.as<int64_t>() + part.count());
        }
        return { { kVoice, make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(frames), static_cast<int64_t>(codebooks_) }, codes)) } };
    }

private:
    static constexpr int          kRate  = 48000;
    static constexpr const char * kVoice = "audio_codes";
    static constexpr size_t       kFrame = 3840; // samples of a frame
    static constexpr size_t       kPart  = 50;   // frames that the codec gets at once

    // A graph of the codec, which takes the sound in parts, and remembers what it needs of those before
    class Stream {
    public:
        Stream(const Model & graphs, const char * name) : graphs_(graphs), name_(name) {
            for (const auto & input : graphs.session(name).inputs()) {
                if (!starts_with(input.name, "past_key_values.")) continue;
                if (input.shape.size() != 4 || input.shape[1] < 1 || input.shape[3] < 1) throw Error("the codec has an unknown kind of cache");
                past_.emplace(input.name, make_value(Tensor(input.dtype, { 1, input.shape[1], 0, input.shape[3] })));
            }
        }
        ValuePtr run(const char * input, ValuePtr value, const char * output) {
            past_[input] = std::move(value);
            const ValueMap out = graphs_.run(name_, past_);
            for (auto & [name, kept] : past_) {
                if (starts_with(name, "past_key_values.")) kept = out.at("present." + name.substr(16));
            }
            return out.at(output);
        }

    private:
        const Model & graphs_;
        const char *  name_;
        ValueMap      past_;
    };

    static ValuePtr row(const Ids & ids) { return make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(ids.size()) }, ids)); }

    Tensor embed(const Ids & ids, size_t of_a_step) const { // [1, steps, size]
        const Shape shape{ 1, static_cast<int64_t>(ids.size() / of_a_step), static_cast<int64_t>(of_a_step) };
        return to_float(*graphs_->run("embed", { { "input_ids", make_value(to_integers(DType::i64, shape, ids)) } }).at("inputs_embeds"));
    }

    static Tensor join(const std::vector<Tensor> & parts) {
        int64_t steps = 0;
        for (const auto & part : parts) steps += part.shape()[1];
        Tensor  out = Tensor::uninitialized(DType::f32, { 1, steps, parts[0].shape()[2] });
        float * to  = out.as<float>();
        for (const auto & part : parts) to = std::copy_n(part.as<float>(), part.count(), to);
        return out;
    }

    int64_t token_of(size_t book, int64_t code) const { return words_ + static_cast<int64_t>(book * codes_) + code; }

    // The steps of a recording
    Ids rows_of(const Tensor & voice) const {
        Ids out;
        for (size_t i = 0; i < voice.count(); ++i) {
            const int64_t code = voice.as<int64_t>()[i];
            if (code < 0 || code >= static_cast<int64_t>(codes_)) throw Error("the speaker is not for this model");
            if (i % codebooks_ == 0) out.push_back(heard_id_);
            out.push_back(token_of(i % codebooks_, code));
        }
        return out;
    }

    void speak(Tensor prompt, const GenerationOptions & options, const TextToAudio::Options & given, generation::Sampler & codes, generation::Sampler & more, std::vector<float> & out) const {
        const auto length = static_cast<size_t>(prompt.shape()[1]);
        size_t     limit  = options.max_new_tokens.value_or(375);
        if (!given.max_new_tokens && given.max_length) limit = *given.max_length > length ? *given.max_length - length : 0;
        limit = std::min(limit, longest_ > length ? longest_ - length : 0);
        if (!limit) throw Error("max_new_tokens or max_length leaves no room for the speech");
        std::vector<generation::Processors> processors; // each codebook looks at its own codes
        for (size_t i = 0; i < codebooks_; ++i) processors.push_back(generation::make_processors(options, { {}, {}, nullptr }, limit));
        std::vector<Ids> said(codebooks_);

        DecoderCache::State state(graphs_, decoder_, decoder_layout_, 1, length + limit);
        state.run->output("hidden_states", Place::cpu);
        Stream   codec(*graphs_, "decode");
        Ids      waiting; // codes that are no sound yet
        ValuePtr next = make_value(std::move(prompt));
        for (size_t frame = 0; frame < limit; ++frame) {
            step(state, next);
            const Ids now = predict(state.run->value("hidden_states"), frame >= options.min_new_tokens.value_or(0), said, processors, codes, more);
            if (now.empty()) break;
            Ids tokens{ spoken_id_ };
            for (size_t i = 0; i < codebooks_; ++i) {
                said[i].push_back(now[i]);
                tokens.push_back(token_of(i, now[i]));
            }
            waiting.insert(waiting.end(), now.begin(), now.end());
            if (waiting.size() == kPart * codebooks_) decode(codec, waiting, out);
            if (frame + 1 < limit) next = make_value(embed(tokens, tokens.size()));
        }
        if (!waiting.empty()) decode(codec, waiting, out);
    }

    static void step(DecoderCache::State & state, const ValuePtr & embeddings) {
        const auto count = static_cast<size_t>(embeddings->shape()[1]);
        Ids        places(count);
        for (size_t i = 0; i < count; ++i) places[i] = static_cast<int64_t>(state.length + i);
        state.run->input("inputs_embeds", embeddings);
        state.run->input("position_ids", row(places));
        state.run->input("attention_mask", row(Ids(state.length + count, 1)));
        state.run->run();
        state.advance(count);
    }

    // The codes of the next frame, or none at the end
    Ids predict(const ValuePtr & hidden, bool can_end, const std::vector<Ids> & said, const std::vector<generation::Processors> & processors, generation::Sampler & codes, generation::Sampler & more) const {
        DecoderCache::State state(graphs_, predictor_, predictor_layout_, 1, 1 + codebooks_);
        state.run->output("logits", Place::cpu);
        step(state, hidden);
        const auto scores = [&] {
            Tensor logits = to_float(*state.run->value("logits"));
            if (logits.count() != 2 + codebooks_ * codes_) throw Error("the code predictor has another number of codes than config.json says");
            return logits;
        };
        Tensor first = scores(); // to go on, or to end
        if (more.pick(first.as<float>(), 2) == 1 && can_end) return {};
        Ids out;
        int64_t token = spoken_id_;
        while (true) {
            step(state, make_value(embed({ token }, 1)));
            const size_t book   = out.size();
            Tensor       logits = scores();
            float *      of     = logits.as<float>() + 2 + book * codes_;
            for (const auto & process : processors[book]) process->process(said[book], of, codes_);
            out.push_back(codes.pick(of, codes_));
            if (out.size() == codebooks_) return out;
            token = token_of(book, out.back());
        }
    }

    void decode(Stream & codec, Ids & codes, std::vector<float> & out) const {
        const size_t frames = codes.size() / codebooks_, count = frames * kFrame;
        const Shape  shape{ 1, static_cast<int64_t>(frames), static_cast<int64_t>(codebooks_) };
        const Tensor both = to_float(*codec.run("audio_codes", make_value(to_integers(DType::i64, shape, codes)), "audio_values"));
        if (both.count() != 2 * count) throw Error("the codec returned another number of samples than expected");
        const float * left = both.as<float>(), * right = left + count;
        for (size_t i = 0; i < count; ++i) out.push_back((left[i] + right[i]) / 2);
        codes.clear();
    }

    // Kept for the next call with the same recording. Null without one, and then the model makes a voice up.
    const Tensor * voice_of(const TextToAudio::Options & options) {
        if (options.prepared_speaker) {
            const auto & values = options.prepared_speaker->values();
            const auto   it     = values.find(kVoice);
            if (it == values.end() || it->second.dtype() != DType::i64 || !it->second.count() || it->second.count() % codebooks_) throw Error("the speaker is not for this model");
            return &it->second;
        }
        if (!options.speaker_audio || options.speaker_audio->samples.empty()) return nullptr;
        const Audio & audio = *options.speaker_audio;
        if (audio.sampling_rate != kRate) throw Error("speaker_audio must have " + std::to_string(kRate) + " samples per second, not " + std::to_string(audio.sampling_rate));
        if (heard_ != audio.samples) {
            voice_ = encode_speaker(audio).at(kVoice)->to_cpu();
            heard_ = audio.samples;
        }
        return &voice_;
    }

    std::shared_ptr<Model>  graphs_;
    Session &               decoder_, &predictor_;
    generation::CacheLayout decoder_layout_, predictor_layout_;
    GenerationOptions       defaults_;
    int64_t                 begin_, end_, sound_, sound_end_, heard_id_, spoken_id_, words_; // `words_`: the size of the vocabulary of the text
    size_t                  codebooks_, codes_, longest_;
    std::vector<float>      heard_;
    Tensor                  voice_;
};

} // namespace

TFCPP_REGISTER(moss_tts_nano) {
    registry.add<TextToAudioModel>({
        "moss_tts_nano",
        [](const ModelContext & c) { return c.has_type({ "moss_tts_nano" }) && c.has_graph("code_predictor"); },
        [](ModelContext & c) { return std::make_unique<MossTTSNano>(c); },
    });
}

} // namespace transformers
