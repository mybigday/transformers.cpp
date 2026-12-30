#include "core/register.h"
#include "math/random.h"
#include "models/common/text_to_audio.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

namespace transformers {

namespace {

using Ids = std::vector<int64_t>;

// Phonon: a decoder that goes on with the latents of a voice and the text, some frames at a time, each made of noise in one step.
// Mimi makes the waveform of all frames.
class GradiumPhononTTS final : public TextToAudioModel {
public:
    explicit GradiumPhononTTS(ModelContext & context) : graphs_(context.model({ { "decoder", "model" }, { "codec", "mimi_decoder" } })), tokenizer_(context.tokenizer()) {
        const auto generation = context.json("generation_config.json");
        auto       processor  = context.json("processor_config.json");
        if (processor.empty()) processor = context.json("preprocessor_config.json");
        defaults_        = GenerationOptions::from_json(generation);
        threshold_       = generation.at("eos_threshold");
        first_end_       = generation.value("min_frames_before_eos", size_t(0));
        sampling_rate_   = processor.at("feature_extractor").at("sampling_rate");
        few_words_       = processor.value("short_text_max_words", size_t(4));
        tail_            = processor.value("frames_after_eos", size_t(2));
        tail_few_words_  = processor.value("frames_after_eos_short_text", size_t(4));
        voice_size_      = context.config().at("audio_prompt_dim");
        latent_size_     = context.config().at("latent_dim");
        frame_rate_      = context.config().at("frame_rate");
        for (const auto & input : graphs_->session("decoder").inputs()) {
            if (input.name == "noise" && input.shape.size() == 3) block_ = input.shape[1];
            if (!starts_with(input.name, kPast)) continue;
            Shape shape = input.shape;
            for (int64_t & d : shape) d = std::max<int64_t>(d, 0); // no tokens yet
            shape.at(0)         = 1;
            empty_[input.name]  = make_value(Tensor(input.dtype, std::move(shape)));
        }
        if (block_ < 1) throw Error("the graph does not say how many frames it makes at a time");
        const auto ids_of = [&](std::initializer_list<const char *> pieces) {
            std::set<int64_t> out;
            for (const char * piece : pieces) {
                if (const auto id = tokenizer_->token_to_id(piece)) out.insert(*id);
            }
            return out;
        };
        sentence_ends_ = ids_of({ ".", "!", "...", "?" });
        clause_ends_   = ids_of({ ",", ";", ":" });
    }

    // Long texts are spoken in parts. The voice and the token that begins the audio are not in the ids: the graph adds them.
    ValueMap encode(const Tokenizer &, const std::string & given, const TextToAudio::Options & options) const override {
        Ids all, lengths, tails;
        for (const auto & part : split(prompt(given, options).text)) {
            const Ids ids = tokens_of(part);
            all.insert(all.end(), ids.begin(), ids.end());
            lengths.push_back(static_cast<int64_t>(ids.size()));
            tails.push_back(static_cast<int64_t>(count_words(part) <= few_words_ ? tail_few_words_ : tail_));
        }
        const auto row = [](const Ids & x) { return make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(x.size()) }, x)); };
        return { { "input_ids", row(all) }, { "lengths", row(lengths) }, { "frames_after_eos", row(tails) } };
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & given) override {
        const auto    options = given.with_defaults(defaults_);
        const double  spread  = options.do_sample.value_or(false) ? options.temperature.value_or(1) : 0; // the variance of the noise
        if (!(spread >= 0) || !std::isfinite(spread)) throw Error("temperature must be 0 or more");
        math::Random  random(options.seed ? *options.seed : std::random_device{}(), 0);
        const Tensor  voice = voice_of(given), ids = tokens.at("input_ids")->to_cpu(), lengths = tokens.at("lengths")->to_cpu(), tails = tokens.at("frames_after_eos")->to_cpu();
        Audio         out{ {}, sampling_rate_ };
        const int64_t * at = ids.as<int64_t>();
        for (size_t i = 0; i < lengths.count(); ++i) {
            const Ids part(at, at + lengths.as<int64_t>()[i]);
            at += part.size();
            const Audio audio = speak(part, voice, static_cast<size_t>(tails.as<int64_t>()[i]), options, static_cast<float>(std::sqrt(spread)), random);
            out.samples.insert(out.samples.end(), audio.samples.begin(), audio.samples.end());
        }
        return out;
    }

private:
    static constexpr const char * kPast = "past_key_values.";
    static constexpr size_t       kLongest = 50; // tokens of a part, unless one clause has more

    Audio speak(const Ids & text, const Tensor & voice, size_t tail, const GenerationOptions & options, float deviation, math::Random & random) const {
        const auto   block  = static_cast<size_t>(block_);
        const size_t prompt = text.size() + static_cast<size_t>(voice.shape()[1]);
        size_t       limit  = static_cast<size_t>(std::ceil((static_cast<double>(text.size()) / 3 + 2) * frame_rate_));
        if (options.max_new_tokens) limit = *options.max_new_tokens;
        else if (options.max_length) limit = *options.max_length > prompt + 1 ? *options.max_length - prompt - 1 : 0;
        if (!limit) throw Error("max_new_tokens or max_length leaves no room for the speech");

        ValueMap values = empty_;
        values["input_ids"]            = make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(text.size()) }, text));
        values["audio_prompt_latents"] = make_value(voice);
        size_t   past = 0, frames = 0, end = limit;
        bool     ended = false;
        ValuePtr latents;
        while (frames < end) {
            const size_t step = block + (frames ? 0 : prompt);
            Ids          positions(step);
            for (size_t i = 0; i < step; ++i) positions[i] = static_cast<int64_t>(past + i);
            past += step;
            Tensor noise(DType::f32, { 1, block_, latent_size_ }); // zeros
            if (deviation > 0) {
                random.normal(noise.as<float>(), noise.count());
                for (size_t i = 0; i < noise.count(); ++i) noise.as<float>()[i] *= deviation;
            }
            values["position_ids"]   = make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(step) }, positions));
            values["attention_mask"] = make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(past) }, Ids(past, 1)));
            values["noise"]          = make_value(std::move(noise));
            const ValueMap result    = graphs_->run("decoder", values);
            for (const auto & [name, value] : result) {
                if (starts_with(name, "present.")) values[kPast + name.substr(8)] = value;
            }
            latents = result.at("audio_latents");
            if (!ended) {
                const Tensor logits = to_float(*result.at("eos_logits"));
                for (size_t i = 0; i < block && !ended; ++i) {
                    if (frames + i < first_end_ || !(logits.as<float>()[i] > threshold_)) continue;
                    ended = true;
                    end   = std::min(limit, frames + i + tail + 1);
                }
            }
            frames += block;
            if (frames == block) { // the prompt is in the cache now
                values["input_ids"]            = make_value(Tensor(DType::i64, { 1, 0 }));
                values["audio_prompt_latents"] = make_value(Tensor(DType::f32, { 1, 0, voice_size_ }));
            }
        }
        const auto count = static_cast<int64_t>(std::min(frames, end));
        return to_audio(*graphs_->run("codec", { { "audio_latents", latents }, { "num_frames", make_value(to_integers(DType::i64, { 1 }, { count })) } }, { "audio_values" }).at("audio_values"), sampling_rate_);
    }

    Tensor voice_of(const TextToAudio::Options & options) const { // the files have all frames of a dimension, and then those of the next one
        const Tensor given  = speaker_embeddings(options, { 1, voice_size_, -1 })->to_cpu();
        const auto   size   = static_cast<size_t>(voice_size_), frames = given.count() / size;
        Tensor       out    = Tensor::uninitialized(DType::f32, { 1, static_cast<int64_t>(frames), voice_size_ });
        for (size_t f = 0; f < frames; ++f) {
            for (size_t d = 0; d < size; ++d) out.as<float>()[f * size + d] = given.as<float>()[d * frames + f];
        }
        return out;
    }

    Ids tokens_of(const std::string & text) const {
        EncodeOptions plain;
        plain.add_special_tokens = false;
        return tokenizer_->encode(text, std::nullopt, plain).ids;
    }

    static size_t count_words(const std::string & text) {
        size_t count = 0;
        bool   space = true;
        for (const char c : text) {
            const bool now = c == ' ' || (c >= '\t' && c <= '\r');
            count += space && !now;
            space = now;
        }
        return count;
    }

    // At the ends of sentences, those that are too long at the ends of clauses, with as many in a part as fit
    std::vector<std::string> split(std::string text) const {
        for (const char * marker : { "<|audio_prompt|>", "<|audio_bos|>", "<|audio_latent|>" }) text = replace_text(std::move(text), marker, "");
        text = trim(text);
        if (text.empty()) throw Error("there is no text to speak");
        const auto is_decimal = [&](const Ids & ids, size_t i) { // "3.5"
            const auto        begin  = ids.begin();
            const std::string before = tokenizer_->decode(Ids(begin + static_cast<std::ptrdiff_t>(i - std::min<size_t>(i, 5)), begin + static_cast<std::ptrdiff_t>(i)));
            const std::string after  = tokenizer_->decode(Ids(begin + static_cast<std::ptrdiff_t>(i), begin + static_cast<std::ptrdiff_t>(std::min(ids.size(), i + 5))));
            const auto        digit  = [](char c) { return c >= '0' && c <= '9'; };
            return before.size() > 1 && before.back() == '.' && digit(before[before.size() - 2]) && !after.empty() && digit(after[0]);
        };
        const auto split_after = [&](const Ids & ids, const std::set<int64_t> & ends, std::vector<Ids> & to) {
            size_t start = 0;
            for (size_t i = 1; i <= ids.size(); ++i) {
                if (i < ids.size() && (!ends.count(ids[i - 1]) || ends.count(ids[i]) || (&ends == &sentence_ends_ && is_decimal(ids, i)))) continue;
                to.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(start), ids.begin() + static_cast<std::ptrdiff_t>(i));
                start = i;
            }
        };
        std::vector<Ids> sentences, segments;
        split_after(tokens_of(text), sentence_ends_, sentences);
        for (const auto & sentence : sentences) {
            if (sentence.size() > kLongest) split_after(sentence, clause_ends_, segments);
            else segments.push_back(sentence);
        }
        std::vector<std::string> out;
        std::string              part;
        size_t                   length = 0;
        const auto               flush  = [&] {
            if (!trim(part).empty()) out.push_back(trim(part));
            part.clear();
            length = 0;
        };
        for (const auto & segment : segments) {
            if (length && length + segment.size() > kLongest) flush();
            part += (part.empty() ? "" : " ") + tokenizer_->decode(segment);
            length += segment.size();
        }
        flush();
        return out;
    }

    std::shared_ptr<Model>           graphs_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    GenerationOptions                defaults_;
    ValueMap                         empty_; // the cache at the beginning
    std::set<int64_t>                sentence_ends_, clause_ends_;
    double                           frame_rate_, threshold_;
    int64_t                          voice_size_, latent_size_, block_ = 0;
    size_t                           first_end_, few_words_, tail_, tail_few_words_;
    int                              sampling_rate_;
};

} // namespace

TFCPP_REGISTER(gradium_phonon_tts) {
    registry.add<TextToAudioModel>({
        "gradium_phonon_tts",
        [](const ModelContext & c) { return c.has_type({ "gradium_phonon_tts" }) && c.has_graph("mimi_decoder"); },
        [](ModelContext & c) { return std::make_unique<GradiumPhononTTS>(c); },
    });
}

} // namespace transformers
