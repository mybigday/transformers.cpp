// Voice activity, speech with the times of words, speech and decisions that models make, with graphs that are functions.
#include "fake_backend.h"
#include "math/ctc_alignment.h"
#include "math/random.h"
#include "transformers/model.h"
#include "transformers/models.h"
#include "transformers/pipeline.h"
#include "transformers/registry.h"
#include "transformers/voices.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>

using namespace transformers;
using json = nlohmann::json;
using Ids  = std::vector<int64_t>;

namespace {

ValuePtr floats(Shape shape, const std::vector<float> & values) { return make_value(Tensor::from(DType::f32, std::move(shape), values)); }
bool     near(double a, double b, double by = 1e-6) { return std::abs(a - b) <= by; }

struct Repo {
    TempDir                      tmp;
    std::shared_ptr<FakeBackend> backend = std::make_shared<FakeBackend>();

    void file(const std::string & name, const json & content) { write(tmp.path / name, content.dump()); }
    void graph(const std::string & name, Graph g) {
        write(tmp.path / "onnx" / (name + ".onnx"), "x");
        backend->graphs[name] = std::move(g);
    }
};

void test_random() {
    math::Random       a(7, 0), b(7, 0), c(7, 1);
    std::vector<float> x(100001), y(x.size()), z(x.size());
    a.normal(x.data(), x.size());
    b.normal(y.data(), y.size());
    c.normal(z.data(), z.size());
    CHECK(x == y && x != z);
    double mean = 0, square = 0, fourth = 0;
    for (const double v : x) mean += v, square += v * v, fourth += v * v * v * v;
    const auto n = static_cast<double>(x.size());
    CHECK(near(mean / n, 0, 0.02) && near(square / n, 1, 0.03) && near(fourth / n, 3, 0.2));
}

void test_alignment() {
    // Against all paths there are, for small ones
    math::Random random(3, 0);
    for (int round = 0; round < 60; ++round) {
        const size_t        frames = 3 + random.next() % 5, classes = 3;
        std::vector<size_t> labels(1 + random.next() % 3);
        for (auto & l : labels) l = 1 + random.next() % (classes - 1);
        std::vector<float> scores(frames * classes);
        random.normal(scores.data(), scores.size());
        double              best = -INFINITY;
        std::vector<size_t> path(frames), best_path;
        const size_t        all = static_cast<size_t>(std::pow(classes, frames));
        for (size_t p = 0; p < all; ++p) {
            std::vector<size_t> written;
            double              score = 0;
            for (size_t t = 0, rest = p; t < frames; ++t, rest /= classes) {
                path[t] = rest % classes;
                score += scores[t * classes + path[t]];
                if (path[t] && (!t || path[t] != path[t - 1])) written.push_back(path[t]);
            }
            if (written == labels && score > best) best = score, best_path = path;
        }
        const auto spans = math::ctc_align(scores.data(), frames, classes, labels);
        CHECK(spans.empty() == best_path.empty());
        size_t i = 0;
        for (size_t t = 0; t < best_path.size(); ++t) {
            if (!best_path[t] || (t && best_path[t] == best_path[t - 1])) continue;
            size_t end = t + 1;
            while (end < frames && best_path[end] == best_path[t]) ++end;
            CHECK(spans.at(i).begin == t && spans[i].end == end);
            ++i;
        }
    }
    CHECK(math::ctc_align(nullptr, 0, 3, { 1 }).empty() && math::ctc_align(nullptr, 5, 3, {}).empty());

    // Two words; the model sees a start at 2, an end at 9, and the second word from 9 to 14
    std::vector<float> logits(2 * 16, -5);
    for (const auto & [frame, end] : { std::pair<size_t, size_t>{ 2, 0 }, { 9, 1 }, { 9, 0 }, { 14, 1 } }) logits[2 * frame + end] = 5;
    std::vector<double>         positions{ 4, 7, 8, 13 };
    const math::BoundaryOptions options{ 4, 3, 0.05 };
    CHECK(math::refine_boundaries(positions, logits.data(), 16, options) && positions == std::vector<double>({ 2, 9, 9, 14 }));
    positions = { 15, 16, 16, 16 }; // no room for two words
    CHECK(!math::refine_boundaries(positions, logits.data(), 16, { 1, 6, 0.05 }) && positions[0] == 15);

    std::vector<float> samples(100, 1);
    for (size_t i = 40; i < 60; ++i) samples[i] = 0.1f;
    CHECK(math::quietest(samples.data(), 100, 10) == 40 && math::quietest(samples.data(), 5, 10) == 2);
}

void test_voice_activity() {
    Repo repo;
    repo.file("config.json", { { "model_type", "silero_vad" }, { "sampling_rate", 1000 }, { "hop_size_ms", 10 }, { "window_size_ms", 12 } });
    // The probability is the last sample; the state counts the frames.
    std::vector<float> contexts;
    repo.graph("model", { { info("input", DType::f32, { -1, -1 }), info("state", DType::f32, { 2, -1, 1 }), info("sr", DType::i64, {}) }, { info("output", DType::f32, { -1, 1 }), info("stateN", DType::f32, { 2, -1, 1 }) }, [&](const ValueMap & in) {
        const Tensor x = in.at("input")->to_cpu(), state = in.at("state")->to_cpu();
        CHECK((x.shape() == Shape{ 1, 12 }) && in.at("sr")->to_cpu().as<int64_t>()[0] == 1000);
        CHECK(static_cast<size_t>(state.as<float>()[0]) % 100 == contexts.size() % 100);
        contexts.push_back(x.as<float>()[0]);
        return ValueMap{ { "output", floats({ 1, 1 }, { x.as<float>()[11] }) }, { "stateN", floats({ 2, 1, 1 }, { state.as<float>()[0] + 1, 0 }) } };
    } });
    Audio audio{ std::vector<float>(1005), 1000 };
    const auto speak = [&](size_t begin, size_t end) { std::fill(audio.samples.begin() + static_cast<std::ptrdiff_t>(begin), audio.samples.begin() + static_cast<std::ptrdiff_t>(end), 1.0f); };
    speak(100, 500);
    speak(520, 600); // a short pause before it
    speak(700, 720); // too short
    const auto p   = pipeline<VoiceActivityDetection>(repo.tmp.path, repo.backend);
    const auto out = p->run(audio);
    CHECK(out.probabilities.size() == 100 && out.frame_length == 0.01 && contexts[0] == 0 && contexts[11] == 1);
    CHECK(out.segments.size() == 1 && near(out.segments[0].start, 0.07) && near(out.segments[0].end, 0.63));
    VoiceActivityDetection::Options options;
    options.speech_pad           = 0;
    options.min_silence_duration = 0.02;
    options.min_speech_duration  = 0.02;
    options.max_speech_duration  = 0.3;
    contexts.clear();
    const auto more = p->run(audio, options).segments;
    CHECK(more.size() == 4 && near(more[0].end, 0.4) && near(more[1].start, 0.4) && near(more[1].end, 0.5) && near(more[3].start, 0.7));
    CHECK_ERROR(p->run({ { 0 }, 8000 }), "8000 samples per second");

    // In parts of any length, it is the same.
    const auto registry = std::make_shared<const Registry>(Registry::builtin());
    ModelContext context(open_model(repo.tmp.path), repo.backend, {}, registry);
    const auto   model  = context.load<VoiceActivityModel>();
    const auto   stream = model->stream(1000);
    contexts.clear();
    std::vector<float> parts;
    for (size_t at = 0, n = 1; at < audio.samples.size(); at += n, n = n * 2 % 37 + 1) {
        const auto got = stream->push(audio.samples.data() + at, std::min(n, audio.samples.size() - at));
        parts.insert(parts.end(), got.begin(), got.end());
    }
    CHECK(parts == out.probabilities);

    // The same speech as events, from audio in parts of any length
    using Stream = VoiceActivityDetection::Stream;
    using Type   = Stream::Event::Type;
    const auto listen = [&](Stream & from, bool finish = true) {
        std::vector<Stream::Event> events;
        const auto                 add = [&](std::vector<Stream::Event> more) { std::move(more.begin(), more.end(), std::back_inserter(events)); };
        for (size_t at = 0, n = 1; at < audio.samples.size(); at += n, n = n * 2 % 37 + 1) add(from.push(audio.samples.data() + at, std::min(n, audio.samples.size() - at)));
        if (finish) add(from.finish());
        return events;
    };
    for (size_t i = 0; i < audio.samples.size(); ++i) audio.samples[i] += static_cast<float>(i) * 1e-5f; // to know each one again
    contexts.clear();
    const auto live   = p->stream(1000);
    auto       events = listen(*live, false);
    CHECK(live->time() == 1 && !live->speaking() && live->probability() < 0.5f);
    CHECK(events.size() > 3 && events.front().type == Type::start && events.back().type == Type::end);
    CHECK(near(events.front().segment.start, 0.07) && near(events.front().segment.end, 0.35)); // 250 ms of speech, and what comes before
    CHECK(near(events.back().segment.start, 0.07) && near(events.back().segment.end, 0.63));
    std::vector<float> heard;
    for (const auto & e : events) heard.insert(heard.end(), e.samples.begin(), e.samples.end());
    CHECK(heard == std::vector<float>(audio.samples.begin() + 70, audio.samples.begin() + 700)); // until the end is certain
    CHECK(std::count_if(events.begin(), events.end(), [](const auto & e) { return e.type == Type::speech; }) == 35);

    // Another one at the same time, with a memory of its own; it finds what run() does.
    const auto ends = [](const std::vector<Stream::Event> & list) {
        std::vector<VoiceActivityDetection::Segment> found;
        for (const auto & e : list) {
            if (e.type == Type::end) found.push_back(e.segment);
        }
        return found;
    };
    contexts.clear();
    live->reset();
    CHECK(live->time() == 0 && live->push({}).empty());
    const auto divided = ends(listen(*p->stream(1000, options)));
    CHECK(divided.size() == more.size());
    for (size_t i = 0; i < more.size(); ++i) CHECK(near(divided[i].start, more[i].start) && near(divided[i].end, more[i].end));

    // The rest of long speech can be short; the end of the audio ends speech; and it can begin again.
    options.min_speech_duration = 0.15;
    options.max_speech_duration = 0.35;
    contexts.clear();
    CHECK(ends(listen(*p->stream(1000, options))).size() == 2 && (contexts.clear(), p->run(audio, options)).segments.size() == 2);
    const std::vector<int16_t> loud(204, 32767);
    contexts.clear();
    const auto microphone = p->stream(1000);
    microphone->set_options(options);
    for (int i = 0; i < 2; ++i) {
        contexts.clear();
        const auto first = microphone->push(loud.data(), loud.size());
        CHECK(first.size() == 6 && first[0].samples.size() == 150 && microphone->speaking());
        const auto last = microphone->finish();
        CHECK(last.size() == 2 && last[0].samples.size() == 4 && last[1].type == Type::end && near(last[1].segment.end, 0.2) && !microphone->speaking());
    }
    CHECK_ERROR(p->stream(8000), "8000 samples per second");
}

json words(const std::vector<std::string> & list, const char * space) {
    json vocab;
    for (size_t i = 0; i < list.size(); ++i) vocab[list[i]] = i;
    return { { "decoder", { { "type", "Metaspace" }, { "replacement", space }, { "prepend_scheme", "always" } } }, { "pre_tokenizer", { { "type", "Metaspace" }, { "replacement", space }, { "prepend_scheme", "always" } } }, { "model", { { "type", "BPE" }, { "vocab", vocab }, { "merges", json::array() }, { "unk_token", list[0] } } } };
}

void test_word_times() { // Cohere Transcribe
    Repo repo;
    repo.file("config.json", { { "model_type", "cohere_asr_v2" }, { "is_encoder_decoder", true }, { "eos_token_id", 1 } });
    repo.file("preprocessor_config.json", { { "feature_extractor_type", "CohereAsrFeatureExtractor" }, { "feature_size", 8 }, { "sampling_rate", 16000 }, { "max_audio_clip_s", 1 }, { "overlap_chunk_second", 0.5 } });
    repo.file("processor_config.json", { { "prompt_template", { "<s>", "<|{language}|>" } }, { "prompt_slots", { { "language", { { "values", { "en", "de" } }, { "default", nullptr }, { "auto", "unklang" } } } } }, { "word_boundary_min_duration_frames", 1 } });
    auto tokenizer = words({ "<unk>", "</s>", "<s>", "<|en|>", "<|unklang|>", "▁a", "b", ",", "▁c" }, "▁");
    for (const int id : { 0, 1, 2, 3, 4 }) tokenizer["added_tokens"].push_back({ { "id", id }, { "content", std::vector<std::string>{ "<unk>", "</s>", "<s>", "<|en|>", "<|unklang|>" }[static_cast<size_t>(id)] }, { "special", true } });
    repo.file("tokenizer.json", tokenizer);
    auto aligner          = words({ "▁", "a", "b", "c" }, "▁");
    aligner["normalizer"] = { { "type", "Replace" }, { "pattern", { { "Regex", "[\\p{P}&&[^.]]" } } }, { "content", "" } };
    repo.file("alignment_tokenizer/tokenizer.json", aligner);

    std::vector<int64_t> lengths;
    repo.graph("encoder_model", { { info("input_features", DType::f32, { 1, -1, 8 }) }, { info("last_hidden_state", DType::f32, { 1, -1, 1 }), info("word_timestamp_logits", DType::f32, { 1, -1, 4 }), info("word_boundary_logits", DType::f32, { 1, -1, 2 }) }, [&](const ValueMap & in) {
        const int64_t frames = in.at("input_features")->shape()[1], states = frames / 8;
        lengths.push_back(frames);
        Tensor scores(DType::f32, { 1, states, 4 }), boundaries(DType::f32, { 1, frames, 2 });
        std::fill_n(scores.as<float>(), scores.count(), -9.0f);
        std::fill_n(boundaries.as<float>(), boundaries.count(), -9.0f);
        const int64_t said[] = { 0, 1, 2, 0, 3, 3 }; // a b _ c c
        for (int64_t t = 0; t < states; ++t) scores.as<float>()[t * 4 + (t < 6 ? said[t] : 0)] = 0;
        for (const auto & [frame, end] : { std::pair<int64_t, int64_t>{ 7, 0 }, { 25, 1 }, { 32, 0 }, { 50, 1 } }) {
            if (frame < frames) boundaries.as<float>()[2 * frame + end] = 9;
        }
        return ValueMap{ { "last_hidden_state", make_value(Tensor(DType::f32, { 1, states, 1 })) }, { "word_timestamp_logits", make_value(scores) }, { "word_boundary_logits", make_value(boundaries) } };
    } });
    Ids prompt;
    repo.graph("decoder_model_merged", { { info("input_ids", DType::i64, { 1, -1 }), info("encoder_hidden_states", DType::f32, { 1, -1, 1 }), info("past_key_values.0.decoder.key", DType::f32, { 1, 1, -1, 1 }) }, { info("logits", DType::f32, { -1, -1, 9 }), info("present.0.decoder.key", DType::f32, { 1, 1, -1, 1 }) }, [&](const ValueMap & in) {
        const Tensor  ids = in.at("input_ids")->to_cpu();
        const int64_t before = in.at("past_key_values.0.decoder.key")->shape()[2], count = ids.shape()[1];
        if (!before) prompt.assign(ids.as<int64_t>(), ids.as<int64_t>() + count);
        const Ids script{ 5, 6, 7, 8, 1 };
        Tensor    logits(DType::f32, { 1, count, 9 });
        logits.as<float>()[(count - 1) * 9 + script.at(static_cast<size_t>(before + count - 2))] = 1;
        return ValueMap{ { "logits", make_value(logits) }, { "present.0.decoder.key", make_value(Tensor(DType::f32, { 1, 1, before + count, 1 })) } };
    } });

    using Task       = AutomaticSpeechRecognition;
    const auto    p = pipeline<Task>(repo.tmp.path, repo.backend);
    Audio         audio{ std::vector<float>(12800, 0.1f), 16000 };
    Task::Options options;
    options.timestamps = Task::Timestamps::word;
    auto out           = p->run(audio, options);
    CHECK(out.text == "ab, c" && prompt == Ids({ 2, 4 }) && lengths == Ids({ 80 })); // without the frame of padding
    CHECK(out.chunks.size() == 2 && out.chunks[0].text == "ab," && near(out.chunks[0].start, 0.07) && near(out.chunks[0].end, 0.25));
    CHECK(out.chunks[1].text == " c" && near(out.chunks[1].start, 0.32) && near(out.chunks[1].end, 0.5));

    // Longer audio is split where it is quiet: here after 0.7 of 1.6 seconds.
    audio.samples.assign(25600, 0.1f);
    std::fill_n(audio.samples.begin() + 11200, 1600, 0.0f);
    lengths.clear();
    options.language = "English";
    out              = p->run(audio, options);
    CHECK(out.text == "ab, c ab, c" && out.language == "en" && prompt == Ids({ 2, 3 }) && lengths == Ids({ 70, 90 }));
    CHECK(out.chunks.size() == 4 && near(out.chunks[2].start, 0.77) && near(out.chunks[3].end, 1.2));
    options.timestamps = Task::Timestamps::segment;
    CHECK(p->run(audio, options).chunks.size() == 1);
    options.language = "french";
    CHECK_ERROR(p->run(audio, options), "does not know the language 'fr'");
}

void test_text_to_audio() {
    Repo repo;
    repo.file("config.json", { { "model_type", "vits" }, { "sampling_rate", 22050 } });
    repo.file("tokenizer.json", words({ "a", "b", "▁" }, "▁"));
    repo.file("tokenizer_config.json", json::object());
    repo.graph("model", { { info("input_ids", DType::i64, { -1, -1 }), info("attention_mask", DType::i64, { -1, -1 }) }, { info("waveform", DType::f32, { -1, -1 }) }, [](const ValueMap & in) {
        const Tensor       ids = in.at("input_ids")->to_cpu();
        std::vector<float> wave(ids.count());
        std::transform(ids.as<int64_t>(), ids.as<int64_t>() + ids.count(), wave.begin(), [](int64_t id) { return static_cast<float>(id); });
        return ValueMap{ { "waveform", floats({ 1, static_cast<int64_t>(wave.size()) }, wave) } };
    } });
    const auto out = pipeline<TextToAudio>(repo.tmp.path, repo.backend)->run("ab");
    CHECK(out.sampling_rate == 22050 && out.samples == std::vector<float>({ 2, 0, 1 }));

    repo.file("tokenizer_config.json", { { "phonemize", true } });
    const auto           p = pipeline<TextToAudio>(repo.tmp.path, repo.backend);
    TextToAudio::Options options;
    CHECK_ERROR(p->run("x", options), "set phonemize");
    options.phonemize = [](const std::string & text) { return text == "x" ? "ba" : ""; };
    CHECK(p->run("x", options).samples == std::vector<float>({ 2, 1, 0 }));
}

void test_codec() { // OuteTTS: the codec is another model or a graph of this one
    Repo repo, other;
    repo.file("config.json", { { "model_type", "qwen2" }, { "architectures", { "Qwen2ForCausalLM" } }, { "eos_token_id", 1 } });
    const std::vector<std::string> list{ "<unk>", "<|im_end|>", "<|im_start|>", "<|text_start|>", "<|text_end|>", "<|audio_start|>", "<|code_start|>", "<|0|>", "<|1|>", "<|2|>" };
    json                           tokenizer = words(list, "▁");
    for (size_t i = 0; i < list.size(); ++i) tokenizer["added_tokens"].push_back({ { "id", i }, { "content", list[i] }, { "special", true } });
    repo.file("tokenizer.json", tokenizer);
    repo.file("tokenizer_config.json", json::object());
    const Graph lm{ { info("input_ids", DType::i64, { -1, -1 }), info("past_key_values.0.key", DType::f32, { -1, 1, -1, 1 }) }, { info("logits", DType::f32, { -1, -1, 10 }), info("present.0.key", DType::f32, { -1, 1, -1, 1 }) }, [](const ValueMap & in) { // writes <|2|><|1|>
        const Tensor  ids    = in.at("input_ids")->to_cpu();
        const int64_t length = ids.shape()[1];
        Tensor        logits(DType::f32, { 1, length, 10 });
        std::fill_n(logits.as<float>(), logits.count(), -100.0f);
        for (int64_t i = 0; i < length; ++i) {
            const int64_t id = ids.as<int64_t>()[i];
            logits.as<float>()[i * 10 + (id == 9 ? 8 : id == 8 ? 1 : 9)] = 100;
        }
        const int64_t all = in.at("past_key_values.0.key")->shape()[2] + length;
        return ValueMap{ { "logits", make_value(logits) }, { "present.0.key", floats({ 1, 1, all, 1 }, std::vector<float>(static_cast<size_t>(all))) } };
    } };
    // Each codec adds a number of its own to the codes, which tells them apart.
    const auto codec = [](float added) {
        return Graph{ { info("codes", DType::i64, { 1, 1, -1 }) }, { info("waveform", DType::f32, { -1, -1 }) }, [added](const ValueMap & in) {
            const Tensor       codes = in.at("codes")->to_cpu();
            std::vector<float> wave(codes.count());
            std::transform(codes.as<int64_t>(), codes.as<int64_t>() + codes.count(), wave.begin(), [added](int64_t code) { return static_cast<float>(code) + added; });
            return ValueMap{ { "waveform", floats({ 1, static_cast<int64_t>(wave.size()) }, wave) } };
        } };
    };
    using Wave       = std::vector<float>;
    const auto speak = [&](const LoadOptions & options = {}) { return pipeline<TextToAudio>(open_model(repo.tmp.path), repo.backend, options)->run("a").samples; };
    repo.graph("model", lm);
    repo.graph("model_q4", lm);
    CHECK_ERROR(speak(), "set 'codec' in LoadOptions::parts, or add its graph to this model as 'onnx/codec_decode.onnx'");

    repo.graph("codec_decode_int8", codec(10));
    CHECK(speak() == Wave({ 12, 11 }));
    LoadOptions options;
    options.dtype = "q4"; // which the codec does not have
    CHECK(speak(options) == Wave({ 12, 11 }));
    repo.graph("codec_decode", codec(20));
    CHECK(speak(options) == Wave({ 22, 21 }));
    repo.graph("codec_decode_q4", codec(30));
    CHECK(speak(options) == Wave({ 32, 31 }) && speak() == Wave({ 22, 21 }));
    options.graph_dtypes = { { "codec_decode", "int8" } };
    CHECK(speak(options) == Wave({ 12, 11 }));
    options.graph_dtypes = { { "codec_decode", "fp16" } }; // asked for by name, so it must be there
    CHECK_ERROR(speak(options), "'onnx/codec_decode' is not available as fp16");

    // The one that the caller gives comes first.
    write(other.tmp.path / "onnx/model_uint8.onnx", "x");
    repo.backend->graphs["model_uint8"] = codec(40);
    options.parts["codec"]              = open_model(other.tmp.path);
    CHECK(speak(options) == Wave({ 42, 41 }));
}

void test_speakers() { // Chatterbox, whose graphs here sing the recording, and then as many ones as the decoder writes
    Repo repo;
    repo.file("config.json", { { "model_type", "chatterbox" }, { "text_config", { { "model_type", "llama" }, { "num_key_value_heads", 1 }, { "hidden_size", 1 }, { "num_attention_heads", 1 } } } });
    repo.file("tokenizer.json", words({ "a", "b", "▁" }, "▁"));
    repo.file("tokenizer_config.json", json::object());
    int heard = 0;
    repo.graph("speech_encoder", { { info("audio_values", DType::f32, { -1, -1 }) }, { info("audio_features", DType::f32, { -1, -1, 1 }), info("audio_tokens", DType::i64, { -1, -1 }), info("speaker_embeddings", DType::f32, { -1, 1 }) }, [&](const ValueMap & in) {
        const float first = in.at("audio_values")->to_cpu().as<float>()[0];
        ++heard;
        return ValueMap{ { "audio_features", floats({ 1, 2, 1 }, { first, first }) }, { "audio_tokens", make_value(Tensor::from(DType::i64, { 1, 1 }, Ids{ 7 })) }, { "speaker_embeddings", floats({ 1, 1 }, { first }) } };
    } });
    repo.graph("embed_tokens", { { info("input_ids", DType::i64, { -1, -1 }), info("position_ids", DType::i64, { -1, -1 }), info("exaggeration", DType::f32, { 1 }) }, { info("inputs_embeds", DType::f32, { -1, -1, 1 }) }, [](const ValueMap & in) {
        const auto ids = in.at("input_ids")->shape();
        return ValueMap{ { "inputs_embeds", make_value(Tensor(DType::f32, { ids[0], ids[1], 1 })) } };
    } });
    repo.graph("language_model", { { info("inputs_embeds", DType::f32, { -1, -1, 1 }), info("past_key_values.0.key", DType::f32, { -1, 1, -1, 1 }) }, { info("logits", DType::f32, { -1, -1, 6563 }), info("present.0.key", DType::f32, { -1, 1, -1, 1 }) }, [](const ValueMap & in) {
        const int64_t length = in.at("inputs_embeds")->shape()[1], all = in.at("past_key_values.0.key")->shape()[2] + length;
        Tensor        logits(DType::f32, { 1, length, 6563 });
        for (int64_t i = 0; i < length; ++i) logits.as<float>()[i * 6563 + 6562] = 100; // ends at once
        return ValueMap{ { "logits", make_value(logits) }, { "present.0.key", make_value(Tensor(DType::f32, { 1, 1, all, 1 })) } };
    } });
    repo.graph("conditional_decoder", { { info("speech_tokens", DType::i64, { -1, -1 }), info("speaker_embeddings", DType::f32, { -1, 1 }) }, { info("waveform", DType::f32, { -1, -1 }) }, [](const ValueMap & in) {
        return ValueMap{ { "waveform", floats({ 1, 2 }, { static_cast<float>(in.at("speech_tokens")->to_cpu().as<int64_t>()[0]), in.at("speaker_embeddings")->to_cpu().as<float>()[0] }) } };
    } });
    using Wave = std::vector<float>;
    const auto speak = pipeline<TextToAudio>(repo.tmp.path, repo.backend);
    CHECK(speak->speaker_sampling_rate() == 24000);
    CHECK_ERROR(speak->create_speaker({ { 1 }, 16000 }), "24000 samples per second, not 16000");
    CHECK_ERROR(speak->create_speaker({ {}, 24000 }), "the recording is empty");
    const auto one = speak->create_speaker({ { 0.25f }, 24000 }), two = speak->create_speaker({ { 0.5f }, 24000 });
    CHECK(heard == 2);
    TextToAudio::Options options;
    CHECK_ERROR(speak->run("a", options), "set speaker_audio or prepared_speaker");
    for (int i = 0; i < 2; ++i) {
        options.prepared_speaker = one;
        CHECK(speak->run("a", options).samples == Wave({ 7, 0.25f }));
        options.prepared_speaker = two;
        CHECK(speak->run("a", options).samples == Wave({ 7, 0.5f }));
    }
    CHECK(heard == 2);

    // As a file, by its name and in another pipeline
    std::filesystem::create_directory(repo.tmp.path / "voices");
    one->save(repo.tmp.path / "voices/amy.speaker");
    write(repo.tmp.path / "voices/amy.wav", "x");
    write(repo.tmp.path / "voices/bob.wav", "x");
    const float numbers[] = { 1, 2 };
    write(repo.tmp.path / "voices/c.bin", std::string(reinterpret_cast<const char *>(numbers), sizeof numbers));
    const Voices voices(*open_model(repo.tmp.path));
    CHECK(voices.names() == std::vector<std::string>({ "amy", "bob", "c" }));
    voices.choose("amy", options);
    CHECK(options.prepared_speaker->values().size() == 3 && !options.speaker_audio);
    CHECK(pipeline<TextToAudio>(repo.tmp.path, repo.backend)->run("a", options).samples == Wave({ 7, 0.25f }) && heard == 2);
    CHECK_ERROR(voices.choose("bob", options), "does not speak like one");
    CHECK_ERROR(voices.choose("bob", options, 24000), "cannot be read here");
    voices.choose("bob", options, 24000, [](std::string_view file, int rate) { return Audio{ { file == "x" ? 0.75f : 0 }, rate }; });
    CHECK(!options.prepared_speaker && speak->run("a", options).samples == Wave({ 7, 0.75f }) && heard == 3);
    voices.choose("c", options);
    CHECK(options.speaker_embeddings == Wave({ 1, 2 }) && !options.speaker_audio);
    CHECK_ERROR(voices.choose("dan", options), "there is no voice 'dan', only: amy, bob, c");

    // What is not one, or not for this model
    const std::string bytes = one->bytes();
    const auto        load  = [](const std::string & file) { return Speaker::load(memory_blob(file.data(), file.size())); };
    CHECK(load(bytes)->values().at("speaker_embeddings").as<float>()[0] == 0.25f);
    const std::string shifted = "x" + bytes; // not aligned
    CHECK(Speaker::load(memory_blob(shifted.data() + 1, bytes.size()))->bytes() == bytes);
    CHECK_ERROR(load(bytes.substr(0, bytes.size() - 1)), "cannot load the speaker: the file is not complete");
    CHECK_ERROR(load("RIFF"), "too short");
    CHECK_ERROR(load(std::string(100, 'x')), "not a safetensors file");
    std::string wrong = bytes;
    wrong.replace(wrong.find("\"F32\""), 5, "\"F64\"");
    CHECK_ERROR(load(wrong), "has a wrong size");
    options                  = {};
    options.prepared_speaker = std::make_shared<Speaker>(one->model(), std::map<std::string, Tensor>{});
    CHECK_ERROR(speak->run("a", options), "the speaker has no 'audio_features'");
    repo.file("tokenizer.json", words({ "a", "b", "c", "▁" }, "▁"));
    options.prepared_speaker = one;
    CHECK_ERROR(pipeline<TextToAudio>(repo.tmp.path, repo.backend)->run("a", options), "made by another model");
}

void test_chinese_with_english() { // Bert-VITS2
    Repo repo;
    repo.file("config.json", { { "model_type", "bert_vits2" } });
    repo.file("processor_config.json", { { "bert_tokenizers", { { "zh", "bert_zh" } } } });
    repo.file("tokenizer_config.json", { { "languages", { "zh" } }, { "add_blank", false } });
    repo.file("tokenizer.json", words({ "_" }, "▁"));
    const std::vector<std::string> phonemes{ "_", "UNK", "SP", "h", "ao", ".", "hh", "ah", "l", "ow", "V", "iy", "d", "n", "t", "zh", "ir", "z", "i0", "y", "van", "En", "E", "AA", "an" };
    json                           vocab;
    for (size_t i = 0; i < phonemes.size(); ++i) vocab[phonemes[i]] = i;
    repo.file("vocab.json", vocab);
    std::filesystem::create_directory(repo.tmp.path / "bert_zh");
    repo.file("bert_zh/tokenizer_config.json", { { "tokenizer_class", "BertTokenizer" } });
    repo.file("bert_zh/tokenizer.json", json::parse(R"({
        "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": false },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "post_processor": { "type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] },
        "model": { "type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                   "vocab": { "[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "好": 3, ".": 4, "hel": 5, "##lo": 6, "don": 7, "'": 8, "t": 9 } } })"));
    std::map<std::string, std::vector<int64_t>> got;
    std::vector<ValueInfo>                      inputs;
    for (const char * name : { "input_ids", "attention_mask", "tone_ids", "language_ids", "word_to_phoneme", "bert_input_ids", "bert_attention_mask" }) inputs.push_back(info(name, DType::i64, { -1, -1 }));
    repo.graph("model", { inputs, { info("waveform", DType::f32, { -1, -1 }) }, [&](const ValueMap & in) {
        for (const auto & [name, value] : in) {
            const Tensor ids = value->to_cpu();
            got[name].assign(ids.as<int64_t>(), ids.as<int64_t>() + ids.count());
        }
        return ValueMap{ { "waveform", floats({ 1, 1 }, { 0 }) } };
    } });
    const auto p    = pipeline<TextToAudio>(repo.tmp.path, repo.backend);
    const auto read = [&](const std::string & text, const TextToAudio::Options & options) {
        got.clear();
        p->run(text, options);
        std::string out;
        for (const int64_t id : got["input_ids"]) out += (out.empty() ? "" : " ") + phonemes[static_cast<size_t>(id)];
        return out;
    };
    std::vector<std::string> asked;
    TextToAudio::Options     options;
    options.phonemize = [&](const std::string & text) {
        asked.push_back(text);
        const std::map<std::string, std::string> known{ { "好", "hao3" }, { "Hello", "həlˈoʊ" }, { "V", "vˈiː" }, { "don't", "dˈoʊnt" }, { "x", "β" } };
        return known.at(text);
    };
    CHECK(read("好Hello好.", options) == "h ao hh ah l ow h ao ." && asked == std::vector<std::string>({ "好", "Hello", "好" }));
    CHECK(got["word_to_phoneme"] == Ids({ 0, 2, 2, 2, 2, 1, 0 }) && got["bert_input_ids"] == Ids({ 1, 3, 5, 6, 3, 4, 2 }));
    CHECK(got["tone_ids"] == Ids({ 3, 3, 0, 0, 0, 0, 3, 3, 0 }));
    CHECK(read("好 V", options) == "h ao SP V iy" && got["word_to_phoneme"] == Ids({ 0, 3, 2, 0 }));
    CHECK(read("don’t", options) == "d ow n t" && got["word_to_phoneme"] == Ids({ 0, 1, 1, 2, 0 }));
    CHECK(read("x", options) == "UNK");
    asked.clear();
    options.phonemize = [&](const std::string & text) {
        asked.push_back(text);
        return text == "好" ? "hao3" : "n";
    };
    read("rock'n'roll 'quoted' O'好'a m² a_b Wi-Fi", options);
    CHECK(asked == std::vector<std::string>({ "rock'n'roll", "quoted", "O", "好", "a", "m", "a_b", "Wi", "Fi" }));
    CHECK(read("好m²", options) == "h ao n UNK" && got["word_to_phoneme"] == Ids({ 0, 2, 2, 0 })); // one token for BERT
    CHECK(read("好😀😀", options) == "h ao UNK UNK" && got["word_to_phoneme"] == Ids({ 0, 2, 2, 0 }));
    CHECK(read("👨\u200d👩❤\ufe0f", options) == "UNK UNK UNK");
    for (const auto & [syllable, two] : std::map<std::string, std::string>{ { "zhi1", "zh ir" }, { "zi", "z i0" }, { "yuan2", "y van" }, { "yan", "y En" }, { "ye", "y E" }, { "an1", "AA an" } }) {
        options.phonemize = [&, said = syllable](const std::string &) { return said; };
        CHECK(read("好", options) == two);
    }
    options.phonemize = [](const std::string &) { return "hen3"; };
    CHECK_ERROR(p->run("好", options), "does not know the pinyin 'hen'");
    options.phonemize = [](const std::string & text) { return text == "好" ? "hao3" : text; }; // as pinyin() does
    CHECK_ERROR(p->run("好Hello", options), "phonemes of 'Hello'");
}

void test_decision() {
    const auto input = Decision::Input::from_json(R"({"state": "b a", "questions": {"which": {"type": "choice", "instructions": "?", "criteria": {"yes": "it is", "no": null}}}})");
    CHECK(input.questions.size() == 1 && input.questions[0].name == "which" && input.questions[0].options.size() == 2 && input.questions[0].options[0].key == "yes" && !input.questions[0].options[1].description);
    CHECK_ERROR(Decision::Input::from_json(R"({"state": "b", "questions": {"which": {"type": "new"}}})"), "which");

    Repo repo;
    repo.file("config.json", { { "model_type", "ml-decision" }, { "ml_decision", { { "labels", { "no", "yes" } } } } });
    repo.file("tokenizer.json", words({ "a", "b", "▁" }, "▁"));
    repo.graph("model", { { info("input_ids", DType::i64, { -1, -1 }) }, { info("probabilities", DType::f32, { -1, 2 }) }, [](const ValueMap &) { return ValueMap{ { "probabilities", floats({ 1, 2 }, { 0.25f, 0.75f }) } }; } });
    const auto p   = pipeline<Decision>(repo.tmp.path, repo.backend);
    const auto out = p->run(input);
    CHECK(out.answers.size() == 1 && out.answers[0].choice == 0 && near(out.answers[0].probabilities[0], 0.75) && near(out.answers[0].probabilities[1], 0.25) && out.input_tokens > 0);
    CHECK(json::parse(out.to_json(input)).at("answers").contains("which"));
    CHECK_ERROR(p->run(Decision::Input::from_json(R"({"state": "b", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {"yes": null, "other": null}}}})")), "must be the labels of the model: no, yes");
}

} // namespace

int main() {
    try {
        test_random();
        test_alignment();
        test_voice_activity();
        test_word_times();
        test_text_to_audio();
        test_codec();
    test_speakers();
        test_chinese_with_english();
        test_decision();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::puts("ok");
}
