#include "core/register.h"
#include "models/common/speech_language.h"
#include "speech/join_parts.h"
#include "speech/transcript.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace speech {

namespace {

// A part of the audio; the same object when it is all of it.
ValueMap features_of(const FeatureExtractor & extract, const Audio & audio, const Window & w, const FeatureOptions & options = {}) {
    if (w.begin == 0 && w.end == audio.samples.size()) return extract(audio, options);
    const auto from = audio.samples.begin();
    return extract({ { from + static_cast<std::ptrdiff_t>(w.begin), from + static_cast<std::ptrdiff_t>(w.end) }, audio.sampling_rate }, options);
}

class Recognizer : public Pipeline<Task> {
public:
    explicit Recognizer(ModelContext & context) : processor_(context.processor()), tokenizer_(context.tokenizer()) {}

    std::vector<Output> run_all(const std::vector<Audio> & inputs, const Options & options) override {
        std::vector<Output> out;
        for (size_t i = 0; i < inputs.size(); ++i) {
            Text text(options, i);
            out.push_back(transcribe(inputs[i], options, text));
            out.back().text = text.finish();
            if (text.cancelled()) out.back().finish = FinishReason::cancelled;
        }
        return out;
    }

protected:
    // Everything but the text and whether it was cancelled, which `text` knows.
    virtual Output transcribe(const Audio & audio, const Options & options, Text & text) = 0;

    std::shared_ptr<const Processor> processor_;
    std::shared_ptr<const Tokenizer> tokenizer_;
};

// For models that say what they hear at each moment. Windows overlap, and of each only the middle is used.
class AlignedRecognizer final : public Recognizer {
public:
    explicit AlignedRecognizer(ModelContext & context) : Recognizer(context), model_(context.load<AlignedSpeechModel>()), frame_(samples_per_frame(context.config(), processor_->feature_extractor())) {
        const std::string space = string_or(context.json("tokenizer_config.json"), "word_delimiter_token");
        if (!space.empty()) space_ = tokenizer_->token_to_id(space);
    }

private:
    Output transcribe(const Audio & audio, const Options & options, Text & text) override {
        constexpr size_t kFrames = 16; // at a time, for the caller to get the text early
        const auto &     extract = processor_->feature_extractor();
        const auto       stream  = model_->begin(options);
        const double     rate    = extract.sampling_rate();
        Output           out;
        if (audio.samples.empty()) return out;

        Audio        longer;
        const auto   silence = static_cast<size_t>(std::lround(model_->silence() * rate));
        const size_t samples = audio.samples.size() + silence, unit = frame_ ? frame_ : static_cast<size_t>(rate / 100);
        if (silence) {
            longer = audio;
            longer.samples.resize(samples);
        }
        auto parts = model_->remembers() ? std::vector<Window>{ { 0, samples, 0, samples } } : windows(samples, unit, extract.sampling_rate(), options, 30, 3);
        if (parts.size() > 1) {
            // Without overlap the last one can be too short for a single frame, so it gets more context, up to a second.
            auto &       last   = parts.back();
            const size_t length = parts.front().end - parts.front().begin, enough = std::min(length, static_cast<size_t>(rate));
            while (last.end - last.begin < enough && last.end - last.begin + unit <= length && last.begin >= unit) last.begin -= unit;
        }

        Decoding                decoding(*tokenizer_, space_);
        std::vector<TimedToken> tokens;
        const auto show = [&](size_t before) {
            std::string added;
            for (size_t i = before; i < tokens.size(); ++i) added += decoding.step(tokens[i].id);
            text.add(added);
        };
        const auto hear = [&](const Window & w) {
            const size_t frames = stream->encode(features_of(extract, silence ? longer : audio, w));
            // Without the length of a frame, the frames are evenly distributed over the audio.
            const double length   = frame_ ? static_cast<double>(frame_) : static_cast<double>(w.end - w.begin) / static_cast<double>(std::max<size_t>(1, frames));
            const auto   frame_at = [&](size_t sample) { return static_cast<size_t>(std::llround(static_cast<double>(sample - w.begin) / length)); };
            const size_t end      = w.end == samples ? frames : std::min(frames, frame_at(w.keep_end));
            const AlignedSpeechModel::Clock clock{ static_cast<double>(w.begin) / rate, length / rate, static_cast<double>(audio.samples.size()) / rate };
            for (size_t t = frame_at(w.keep_begin); t < end && !text.cancelled(); t += kFrames) {
                const size_t before = tokens.size();
                stream->decode(t, std::min(end, t + kFrames), clock, tokens);
                show(before);
            }
        };
        try {
            for (const auto & w : parts) {
                if (text.cancelled()) break;
                throw_if_stopped();
                hear(w);
            }
        } catch (const Cancelled &) {
            out.finish = FinishReason::cancelled;
        }
        if (!text.cancelled()) {
            const size_t before = tokens.size();
            stream->finish(tokens);
            show(before);
        }
        text.add(decoding.finish());
        out.language = stream->language();
        if (options.timestamps != Timestamps::none) out.chunks = words_of(tokens, Decoding(*tokenizer_, space_));
        if (options.timestamps == Timestamps::segment) out.chunks = segments_of(out.chunks);
        return out;
    }

    std::unique_ptr<AlignedSpeechModel> model_;
    size_t                              frame_; // in samples; 0: not known
    std::optional<int64_t>              space_;
};

// For models that generate text. Those with timestamps find their way through long audio themselves, unless the caller
// wants it in chunks.
class Seq2SeqRecognizer final : public Recognizer {
public:
    explicit Seq2SeqRecognizer(ModelContext & context) : Recognizer(context), model_(context.load<SpeechSeq2SeqModel>()) {}

private:
    Output transcribe(const Audio & audio, const Options & options, Text & text) override {
        const auto & extract = processor_->feature_extractor();
        const double rate    = extract.sampling_rate();
        const size_t samples = audio.samples.size();
        const bool   quiet = model_->quiet_search() > 0; // then parts do not have to overlap, whatever their length is
        const bool   chunks = options.chunk_length_s > 0 && !quiet, words = options.timestamps == Timestamps::word;
        const bool   word_times = !model_->has_timestamps() && model_->has_word_times() && options.timestamps != Timestamps::none;
        if (options.timestamps != Timestamps::none && !model_->has_timestamps() && !word_times) throw Error("the model has no timestamps");
        if (options.chunk_length_s * rate > static_cast<double>(model_->window())) {
            throw Error("the model hears " + std::to_string(model_->window() / static_cast<size_t>(rate)) + " seconds at a time, so chunk_length_s must not be more");
        }
        const auto stream = model_->begin(options);
        Output     out;
        if (samples == 0) return out;

        // Without timestamps there may be nothing to join parts by, so they do not overlap unless the caller wants chunks.
        const size_t length = options.chunk_length_s > 0 ? static_cast<size_t>(options.chunk_length_s * rate) : model_->window();
        const auto   parted = quiet                       ? windows_between_words(audio.samples, length, std::min(model_->quiet_search(), length / 2), extract.sampling_rate())
                          : chunks || !model_->has_timestamps() ? windows(samples, 1, extract.sampling_rate(), options, static_cast<double>(model_->window()) / rate, 0)
                                                                : std::vector<Window>{ { 0, samples, 0, samples } };
        std::vector<Part>       parts;
        std::vector<TimedToken> timed;
        bool                    stopped = false;
        for (const auto & w : parted) {
            const auto seconds = [&](size_t n) { return static_cast<double>(n) / rate; };
            Decoding   decoding(*tokenizer_);
            bool       first = !chunks && w.begin; // of a later part
            // The text of chunks is certain only when they are joined.
            const auto on_tokens = [&](const std::vector<int64_t> & ids) {
                std::string added;
                for (const int64_t id : ids) added += decoding.step(id);
                if (chunks || added.empty()) return true;
                if (first) added = (has_spaces(stream->language(), text.so_far()) ? " " : "") + trim_left(added);
                first = false;
                return text.add(added);
            };
            std::vector<SpeechSeq2SeqModel::Token> tokens;
            try {
                throw_if_stopped();
                tokens = stream->generate(features_of(extract, audio, w, { false }), w.end - w.begin, on_tokens);
            } catch (const Cancelled &) {
                stopped = true;
                break;
            }
            if (!chunks) text.add(decoding.finish());
            if (word_times) {
                for (const auto & t : tokens) timed.push_back({ t.id, seconds(w.begin) + t.start, seconds(w.begin) + t.end });
                if (text.cancelled()) break;
                continue;
            }
            if (words) shorten_punctuation(tokens);
            parts.push_back({ std::move(tokens), seconds(w.end - w.begin), seconds(w.keep_begin - w.begin), seconds(w.end - w.keep_end) });
            if (text.cancelled()) break;
        }
        out.finish   = stopped ? FinishReason::cancelled : stream->finish();
        out.language = stream->language();

        if (word_times) {
            out.chunks = words_of(timed, Decoding(*tokenizer_), has_spaces(out.language, text.so_far()));
            if (!words) out.chunks = segments_of(out.chunks);
        } else if (chunks || options.timestamps != Timestamps::none) {
            for (auto & s : join_parts(*tokenizer_, parts, words, has_spaces(out.language, ""))) {
                if (chunks) text.add(s.chunk.text);
                if (options.timestamps == Timestamps::segment) out.chunks.push_back(std::move(s.chunk));
                if (words) out.chunks.insert(out.chunks.end(), s.words.begin(), s.words.end());
            }
        }
        return out;
    }

    // Nobody says it, so the pause after it is not a part of it.
    void shorten_punctuation(std::vector<SpeechSeq2SeqModel::Token> & tokens) const {
        constexpr double kLength = 0.02;
        for (auto & t : tokens) {
            if (t.time) continue;
            const auto found = words_of({ { t.id } }, Decoding(*tokenizer_));
            if (found.size() == 1 && all_punctuation(found[0].text)) t.end = std::min(t.start + kLength, t.end);
        }
    }

    std::unique_ptr<SpeechSeq2SeqModel> model_;
};

} // namespace

} // namespace speech

TFCPP_REGISTER(automatic_speech_recognition) {
    registry.add<AutomaticSpeechRecognition>({
        AlignedSpeechModel::name,
        [](const ModelContext & c) { return c.supports<AlignedSpeechModel>(); },
        [](ModelContext & c) { return std::make_unique<speech::AlignedRecognizer>(c); },
    });
    registry.add<AutomaticSpeechRecognition>({
        SpeechSeq2SeqModel::name,
        [](const ModelContext & c) { return c.supports<SpeechSeq2SeqModel>(); },
        [](ModelContext & c) { return std::make_unique<speech::Seq2SeqRecognizer>(c); },
    });
}

} // namespace transformers
