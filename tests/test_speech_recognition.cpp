// Speech recognition with graphs that are functions here: no runtime or real model needed. They read what to say from
// the audio itself, so an error of one frame anywhere shows in the text.
#include "check.h"
#include "fake_backend.h"
#include "math/quantize.h"
#include "models/common/hotwords.h"
#include "models/common/transducer_beam_search.h"
#include "nlohmann/json.hpp"
#include "pipeline/speech/transcript.h"
#include "pipeline/speech/join_parts.h"
#include "transformers/decoder.h"
#include "transformers/models.h"
#include "utils/json.h"
#include "utils/string.h"
#include "utils/tensor_conversion.h"

#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <random>

namespace fs = std::filesystem;
using namespace transformers;
using nlohmann::json;
using Task = AutomaticSpeechRecognition;

namespace {

const auto backend = std::make_shared<FakeBackend>();

// A model whose tokens are 0 for the blank, then a word or a part of one each.
const std::vector<std::string> kPieces{ "<b>", "\u2581one", "\u2581two", "\u2581th", "ree", ".", "\u4eca", "\u5929", "<|yue|>" };

std::shared_ptr<Pipeline<Task>> make(const fs::path & dir, const json & config, const json & features, const std::map<std::string, Graph> & graphs) {
    json vocab;
    for (size_t i = 0; i < kPieces.size(); ++i) vocab[kPieces[i]] = i;
    write(dir / "tokenizer.json", json{ { "added_tokens", { { { "id", 0 }, { "content", "<b>" }, { "special", true } }, { { "id", 8 }, { "content", "<|yue|>" }, { "special", true } } } },
                                        { "decoder", { { "type", "Metaspace" }, { "replacement", "\u2581" }, { "prepend_scheme", "always" } } },
                                        { "model", { { "type", "WordLevel" }, { "unk_token", "<b>" }, { "vocab", vocab } } } }
                                      .dump());
    write(dir / "config.json", config.dump());
    write(dir / "preprocessor_config.json", features.dump());
    backend->graphs = graphs;
    for (const auto & [name, graph] : graphs) write(dir / "onnx" / (name + ".onnx"), "");
    return pipeline<Task>(dir, backend);
}

// 10 samples for each number, which the graphs read from the first of them.
Audio audio_of(const std::vector<int> & numbers) {
    Audio a;
    a.sampling_rate = 100;
    for (const int n : numbers) a.samples.insert(a.samples.end(), 10, static_cast<float>(n) / 100);
    return a;
}
std::vector<int> numbers_in(const Value & samples) {
    const Tensor     x = samples.to_cpu();
    std::vector<int> out;
    for (size_t i = 0; i < x.count(); i += 10) out.push_back(static_cast<int>(std::lround(x.as<float>()[i] * 100)));
    return out;
}

const json kWaveform{ { "feature_extractor_type", "Wav2Vec2FeatureExtractor" }, { "sampling_rate", 100 }, { "do_normalize", false }, { "return_attention_mask", false } };

// [rows, size], with a 1 for the number of each row
Tensor one_hot(Shape shape, const std::vector<int> & numbers) {
    Tensor     out(DType::f32, std::move(shape));
    const auto size = static_cast<size_t>(out.shape().back());
    for (size_t i = 0; i < numbers.size(); ++i) out.as<float>()[i * size + static_cast<size_t>(numbers[i])] = 1;
    return out;
}

bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

void test_ctc(const fs::path & dir) {
    size_t      runs = 0;
    const Graph graph{ { info("input_values", DType::f32, { 1, -1 }) }, { info("logits", DType::f32, { 1, -1, 8 }) }, [&](const ValueMap & in) {
        ++runs;
        const auto numbers = numbers_in(*in.at("input_values"));
        return ValueMap{ { "logits", make_value(one_hot({ 1, static_cast<int64_t>(numbers.size()), 8 }, numbers)) } };
    } };
    const auto    p = make(dir, { { "model_type", "wav2vec2" }, { "architectures", { "Wav2Vec2ForCTC" } }, { "pad_token_id", 0 }, { "conv_stride", { 5, 2 } } }, kWaveform, { { "model", graph } });
    Task::Options o;
    o.timestamps   = Task::Timestamps::word;
    const auto out = p->run(audio_of({ 0, 1, 1, 0, 1, 3, 3, 4, 0, 5, 0, 2 }), o);
    CHECK(out.text == "one one three. two" && out.finish == FinishReason::stop && out.chunks.size() == 4 && runs == 1);
    CHECK(out.chunks[0].text == "one" && near(out.chunks[0].start, 0.1) && near(out.chunks[0].end, 0.3));
    CHECK(out.chunks[2].text == " three." && near(out.chunks[2].start, 0.5) && near(out.chunks[2].end, 1.0));
    o.timestamps        = Task::Timestamps::segment;
    const auto segments = p->run(audio_of({ 0, 1, 1, 0, 1, 3, 3, 4, 0, 5, 0, 2 }), o).chunks;
    CHECK(segments.size() == 2 && segments[0].text == "one one three." && segments[1].text == " two");

    // Windows change nothing, wherever they meet, and the parts that the caller gets are the text.
    std::mt19937     random(3);
    std::vector<int> numbers;
    for (int i = 0; i < 400; ++i) numbers.push_back(static_cast<int>(random() % 6));
    const auto  audio  = audio_of(numbers);
    o.timestamps       = Task::Timestamps::word;
    const auto  whole  = p->run(audio, o); // 40 seconds, so there are already two windows
    std::string shown;
    o.on_text = [&](size_t, const std::string & t) { return shown += t, true; };
    for (const double length : { 1.0, 1.7, 3.0, 29.0, 100.0 }) {
        o.chunk_length_s = length;
        shown.clear();
        const auto split = p->run(audio, o);
        CHECK(split.text == whole.text && shown == split.text && split.chunks.size() == whole.chunks.size());
        for (size_t i = 0; i < whole.chunks.size(); ++i) CHECK(split.chunks[i].text == whole.chunks[i].text && near(split.chunks[i].start, whole.chunks[i].start) && near(split.chunks[i].end, whole.chunks[i].end));
    }
    o.stride_length_s = 0;
    for (const double length : { 1.3, 1.7, 3.0 }) {
        o.chunk_length_s = length;
        shown.clear();
        CHECK(p->run(audio, o).text == whole.text && shown == whole.text);
    }
    o.stride_length_s.reset();
    o.chunk_length_s = 1;
    o.on_text        = [](size_t, const std::string &) { return false; };
    CHECK(p->run(audio, o).finish == FinishReason::cancelled);
    o.on_text         = nullptr;
    o.stride_length_s = 0.5;
    CHECK_ERROR(p->run(audio, o), "more than twice");
    o = {};
    CHECK(p->run(Audio{ {}, 100 }, o).text.empty() && p->run(audio_of({ 0, 0, 0 }), o).text.empty());
    o.language = "en";
    CHECK_ERROR(p->run(audio, o), "no choice of languages");
    o      = {};
    o.task = "translate";
    CHECK_ERROR(p->run(audio, o), "only transcribe");
    CHECK_ERROR(p->run(Audio{ { 0, 0 }, 16000 }), "100");

    Graph broken = graph;
    broken.run   = [](const ValueMap &) {
        Tensor t(DType::f32, { 1, 1, 8 });
        for (int i = 0; i < 8; ++i) t.as<float>()[i] = std::nanf("");
        return ValueMap{ { "logits", make_value(t) } };
    };
    CHECK_ERROR(make(dir, { { "model_type", "wav2vec2" }, { "architectures", { "Wav2Vec2ForCTC" } } }, kWaveform, { { "model", broken } })->run(audio_of({ 1 })), "NaN");
}

void test_sensevoice(const fs::path & dir) {
    int64_t              language = -1;
    std::vector<int64_t> frames;
    // Four tags, of which the first is the language, then "one" in the last frame
    const Graph graph{ { info("input_features", DType::f32, { 1, -1, 560 }), info("attention_mask", DType::i64, { 1, -1 }), info("language", DType::i64, { 1 }), info("textnorm", DType::i64, { 1 }) },
                       { info("logits", DType::f32, { 1, -1, 9 }) }, [&](const ValueMap & in) {
        language = in.at("language")->to_cpu().as<int64_t>()[0];
        CHECK(in.at("textnorm")->to_cpu().as<int64_t>()[0] == 15);
        frames.push_back(in.at("input_features")->shape()[1]);
        std::vector<int> ids(static_cast<size_t>(frames.back()) + 4, 0);
        ids.front() = 8;
        ids[1]      = 2; // a tag is not text
        ids.back()  = 1;
        return ValueMap{ { "logits", make_value(one_hot({ 1, frames.back() + 4, 9 }, ids)) } };
    } };
    const auto p = make(dir, { { "model_type", "sensevoice" }, { "blank_id", 0 }, { "lid_dict", { { "auto", 0 }, { "zh", 3 }, { "en", 4 }, { "yue", 7 }, { "ja", 11 }, { "ko", 12 } } }, { "textnorm_dict", { { "withitn", 14 }, { "woitn", 15 } } } },
                        { { "feature_extractor_type", "SenseVoiceFeatureExtractor" }, { "sampling_rate", 16000 }, { "cmvn_shift", std::vector<float>(560, 0.0f) }, { "cmvn_scale", std::vector<float>(560, 1.0f) } }, { { "model", graph } });
    const auto  audio = [](size_t samples) { return Audio{ std::vector<float>(samples, 0.1f), 16000 }; };
    Task::Options o;
    const std::pair<const char *, int64_t> languages[] = { { "", 0 }, { "auto", 0 }, { "yue", 7 }, { "YUE", 7 }, { "<|yue|>", 7 }, { "Cantonese", 7 }, { "chinese", 3 }, { "Mandarin", 3 }, { "English", 4 }, { "japanese", 11 }, { "korean", 12 } };
    for (const auto & [name, id] : languages) {
        o.language     = name;
        const auto out = p->run(audio(16000), o);
        CHECK(language == id && out.text == "one" && out.language == "yue");
    }
    for (const char * name : { "french", "klingon" }) {
        o.language = name;
        CHECK_ERROR(p->run(audio(16000), o), "only: auto, en, ja, ko, yue, zh");
    }

    // 96 frames of the filter bank are 16 for the model, and one more is another.
    const std::pair<size_t, int64_t> lengths[] = { { 400, 1 }, { 15759, 16 }, { 15760, 17 } };
    for (const auto & [samples, count] : lengths) {
        frames.clear();
        p->run(audio(samples));
        CHECK(frames == std::vector<int64_t>{ count });
    }
    for (const size_t samples : { 1, 160, 399 }) CHECK_ERROR(p->run(audio(samples)), "too short");

    // However little is left for the last window, it is heard, and no window is longer than the caller wants.
    o                 = {};
    o.chunk_length_s  = 1.92;
    o.stride_length_s = 0;
    for (const size_t rest : { 1, 100, 399, 400, 960, 5000 }) {
        frames.clear();
        p->run(audio(30720 + rest), o);
        CHECK(frames.size() == 2 && frames[0] == 32 && frames[1] >= 16 && frames[1] <= 32);
    }
}

// The state is how many tokens the decoder has seen, and the last one. A frame says a token and a duration: 10 * d + id.
void test_tdt(const fs::path & dir) {
    size_t                       predictions = 0;
    const Shape                  state{ 1, 1, 2 };
    std::map<std::string, Graph> graphs;
    graphs["encoder_model"] = { { info("input_values", DType::f32, { 1, -1 }) }, { info("last_hidden_state", DType::f32, { 1, -1, 1 }), info("encoder_lengths", DType::i64, { 1 }) }, [](const ValueMap & in) {
        const auto numbers = numbers_in(*in.at("input_values"));
        const auto count   = static_cast<int64_t>(numbers.size());
        // One more than there are: only the length tells
        return ValueMap{ { "last_hidden_state", make_value(Tensor::from<float>(DType::f32, { 1, count + 1, 1 }, [&] {
                               std::vector<float> v;
                               for (const int n : numbers) v.push_back(static_cast<float>(n));
                               v.push_back(2);
                               return v;
                           }())) },
                         { "encoder_lengths", make_value(Tensor::from<int64_t>(DType::i64, { 1 }, { count })) } };
    } };
    graphs["decoder_model"] = { { info("input_ids", DType::i64, { 1, 1 }), info("past_state.h", DType::f32, state), info("past_state.c", DType::f32, state) },
                                { info("decoder_hidden_states", DType::f32, { 1, 1, 2 }), info("present_state.h", DType::f32, state), info("present_state.c", DType::f32, state) }, [&](const ValueMap & in) {
        const Tensor h = in.at("past_state.h")->to_cpu(), c = in.at("past_state.c")->to_cpu(), ids = in.at("input_ids")->to_cpu();
        CHECK(h.as<float>()[0] == c.as<float>()[0]);
        ++predictions;
        const auto next = Tensor::from<float>(DType::f32, state, { h.as<float>()[0] + (ids.as<int64_t>()[0] ? 1.0f : 0.0f), static_cast<float>(ids.as<int64_t>()[0]) });
        return ValueMap{ { "decoder_hidden_states", make_value(next) }, { "present_state.h", make_value(next) }, { "present_state.c", make_value(next) } };
    } };
    graphs["joint_model"] = { { info("encoder_hidden_states", DType::f32, { 1, 1, 1 }), info("decoder_hidden_states", DType::f32, { 1, 1, 2 }) },
                              { info("token_logits", DType::f32, { 1, 8 }), info("duration_logits", DType::f32, { 1, 4 }) }, [](const ValueMap & in) {
        const int   frame = static_cast<int>(in.at("encoder_hidden_states")->to_cpu().as<float>()[0]);
        const float last  = in.at("decoder_hidden_states")->to_cpu().as<float>()[1];
        int         id = frame % 10, duration = frame / 10;
        if (duration == 0 && id == 3 && last == 3) id = 4; // two tokens of one frame: the second one needs the first
        else if (duration == 0 && id == 4 && last == 4) id = 0;
        if (last == 4 && frame == 3) id = 0;
        return ValueMap{ { "token_logits", make_value(one_hot({ 1, 8 }, { id })) }, { "duration_logits", make_value(one_hot({ 1, 4 }, { duration })) } };
    } };
    const json config{ { "model_type", "parakeet_tdt" }, { "blank_token_id", 0 }, { "durations", { 0, 1, 2, 3 } }, { "decoder_hidden_size", 2 }, { "num_decoder_layers", 1 }, { "max_symbols_per_step", 3 }, { "conv_stride", { 5, 2 } } };
    const auto p = make(dir, config, kWaveform, graphs);
    Task::Options o;
    o.timestamps = Task::Timestamps::word;
    // "three" in frame 1, a blank that skips 2 frames, "one" that skips 1 and "two" with a full stop
    const auto out = p->run(audio_of({ 0, 3, 20, 12, 21, 12, 12, 15, 10 }), o);
    CHECK(out.text == "three one two." && out.chunks.size() == 3 && predictions == 6);
    CHECK(near(out.chunks[0].start, 0.1) && near(out.chunks[0].end, 0.2) && near(out.chunks[1].start, 0.4) && near(out.chunks[1].end, 0.6) && near(out.chunks[2].start, 0.6) && near(out.chunks[2].end, 0.8));
    // A model that never goes on is stopped after max_symbols_per_step.
    CHECK(p->run(audio_of({ 1, 12 })).text == "one one one two");

    // A duration may reach into the next window.
    std::mt19937     random(5);
    std::vector<int> numbers;
    for (int i = 0; i < 300; ++i) numbers.push_back(static_cast<int>(10 * (1 + random() % 3) + random() % 6));
    const auto audio = audio_of(numbers);
    const auto whole = p->run(audio, o);
    for (const double length : { 1.0, 1.3, 7.0 }) {
        o.chunk_length_s = length;
        const auto split = p->run(audio, o);
        CHECK(split.text == whole.text && split.chunks.size() == whole.chunks.size());
        for (size_t i = 0; i < whole.chunks.size(); ++i) CHECK(near(split.chunks[i].start, whole.chunks[i].start) && near(split.chunks[i].end, whole.chunks[i].end));
    }
}

// Each chunk of 4 rows gives 2 frames. The state counts the chunks, and every third frame says the token after the last.
void test_zipformer(const fs::path & dir) {
    std::map<std::string, Graph> graphs;
    graphs["encoder_model"] = { { info("x", DType::f32, { 1, 6, 80 }), info("seen", DType::i64, { 1 }) }, { info("encoder_out", DType::f32, { 1, 2, 1 }), info("new_seen", DType::i64, { 1 }) }, [](const ValueMap & in) {
        const auto seen = in.at("seen")->to_cpu().as<int64_t>()[0];
        return ValueMap{ { "encoder_out", make_value(Tensor::from<float>(DType::f32, { 1, 2, 1 }, { static_cast<float>(2 * seen), static_cast<float>(2 * seen + 1) })) },
                         { "new_seen", make_value(Tensor::from<int64_t>(DType::i64, { 1 }, { seen + 1 })) } };
    } };
    graphs["decoder_model"] = { { info("y", DType::i32, { 1, 2 }) }, { info("decoder_out", DType::f32, { 1, 2 }) }, [](const ValueMap & in) {
        const Tensor y = in.at("y")->to_cpu();
        return ValueMap{ { "decoder_out", make_value(Tensor::from<float>(DType::f32, { 1, 2 }, { static_cast<float>(y.as<int32_t>()[0]), static_cast<float>(y.as<int32_t>()[1]) })) } };
    } };
    graphs["joint_model"] = { { info("encoder_out", DType::f32, { 1, 1 }), info("decoder_out", DType::f32, { 1, 2 }) }, { info("logit", DType::f32, { 1, 8 }) }, [](const ValueMap & in) {
        const int    frame = static_cast<int>(in.at("encoder_out")->to_cpu().as<float>()[0]);
        const Tensor last  = in.at("decoder_out")->to_cpu();
        CHECK(last.as<float>()[1] == 0 || last.as<float>()[0] == last.as<float>()[1] - 1);
        return ValueMap{ { "logit", make_value(one_hot({ 1, 8 }, { frame % 3 == 1 && last.as<float>()[1] < 7 ? static_cast<int>(last.as<float>()[1]) + 1 : 0 })) } };
    } };
    const auto p = make(dir, { { "model_type", "zipformer_transducer" }, { "chunk_size", 4 }, { "chunk_padding", 2 }, { "subsampling_factor", 2 }, { "context_size", 2 }, { "blank_token_id", 0 }, { "encoder_states", { { "seen", { { "dtype", "int64" }, { "shape", { 1 } } } } } } },
                        { { "feature_extractor_type", "ZipformerFeatureExtractor" }, { "sampling_rate", 16000 }, { "num_mel_bins", 80 } }, graphs);
    Task::Options o;
    o.timestamps   = Task::Timestamps::word;
    const auto out = p->run(Audio{ std::vector<float>(16000), 16000 }, o); // frames of 20 ms
    CHECK(out.text == "one two three.\u4eca\u5929" && out.chunks.size() == 5);
    CHECK(near(out.chunks[1].start, 0.08) && near(out.chunks[2].start, 0.14) && near(out.chunks[2].end, 0.28) && out.chunks[4].text == "\u5929" && near(out.chunks[4].end, 0.40));
    CHECK(p->run(Audio{ {}, 16000 }).text.empty());
}

// Each frame says its token and its duration, 10 * duration + id. The decoder shows the last two tokens, and its state
// counts them. The languages are only told apart by what the graphs are given.
void test_offline_transducer(const fs::path & dir) {
    const Shape state{ 1, 1, 2 };
    int64_t     language = 0;
    std::map<std::string, Graph> graphs;
    graphs["encoder_model"] = { { info("input_features", DType::f32, { 1, -1, 80 }), info("language", DType::i64, { 1 }) }, { info("last_hidden_state", DType::f32, { 1, -1, 1 }) }, [&](const ValueMap & in) {
        language = in.at("language")->to_cpu().as<int64_t>()[0];
        const std::vector<float> says{ 1, 2, 12, 0, 13, 4, 14, 20, 11, 15 }; // what the model hears in 40 frames
        return ValueMap{ { "last_hidden_state", make_value(Tensor::from<float>(DType::f32, { 1, 10, 1 }, says)) } };
    } };
    const auto decoder = [&](bool lstm) {
        std::vector<ValueInfo> in{ info("input_ids", DType::i64, { 1, 2 }) }, out{ info("decoder_hidden_states", DType::f32, { 1, 1, 2 }) };
        for (const char * name : { "h", "c" }) {
            if (!lstm) break;
            in.push_back(info((std::string("past_state.") + name).c_str(), DType::f32, state));
            out.push_back(info((std::string("present_state.") + name).c_str(), DType::f32, state));
        }
        return Graph{ in, out, [state, lstm](const ValueMap & given) {
            const Tensor ids = given.at("input_ids")->to_cpu();
            ValueMap     made;
            float        count = 0;
            if (lstm) {
                count = given.at("past_state.h")->to_cpu().as<float>()[0] + 1; // also for the blank at the beginning
                for (const char * name : { "present_state.h", "present_state.c" }) made[name] = make_value(Tensor::from<float>(DType::f32, state, { count, 0 }));
            }
            made["decoder_hidden_states"] = make_value(Tensor::from<float>(DType::f32, { 1, 1, 2 }, { static_cast<float>(ids.as<int64_t>()[0] * 10 + ids.as<int64_t>()[1]), count }));
            return made;
        } };
    };
    std::vector<float> seen; // by the joint graph
    const auto joint = [&](bool durations) {
        std::vector<ValueInfo> out{ info("token_logits", DType::f32, { 1, 1, 9 }) };
        if (durations) out.push_back(info("duration_logits", DType::f32, { 1, 1, 3 }));
        return Graph{ { info("encoder_hidden_states", DType::f32, { 1, 1, 1 }), info("decoder_hidden_states", DType::f32, { 1, 1, 2 }), info("language", DType::i64, { 1 }) }, out, [&seen, durations, &language](const ValueMap & in) {
            const int  frame = static_cast<int>(in.at("encoder_hidden_states")->to_cpu().as<float>()[0]);
            const auto last  = in.at("decoder_hidden_states")->to_cpu();
            CHECK(in.at("language")->to_cpu().as<int64_t>()[0] == language);
            seen.assign(last.as<float>(), last.as<float>() + 2);
            const int id = frame % 10, again = static_cast<int>(last.as<float>()[0]) % 10;
            ValueMap  made{ { "token_logits", make_value(one_hot({ 1, 1, 9 }, { durations || id != again ? id : 0 })) } };
            // A blank with 0 frames as its best duration, and then 2
            if (durations) made["duration_logits"] = make_value(Tensor::from<float>(DType::f32, { 1, 1, 3 }, { frame / 10 == 0 ? 3.0f : 0.0f, frame / 10 == 1 ? 3.0f : 0.0f, frame / 10 == 2 ? 3.0f : 1.0f }));
            return made;
        } };
    };
    json config{ { "model_type", "zapformer_tdt" }, { "languages", { "en", "zh-Hans", "zh-Hant", "no-Bokm\u00e5l" } }, { "context_size", 2 }, { "durations", { 0, 1, 2 } }, { "max_symbols_per_step", 2 },
                 { "subsampling_factor", 4 }, { "min_input_frames", 16 }, { "max_input_frames", 200 } };
    const json features{ { "feature_extractor_type", "ZipformerFeatureExtractor" }, { "sampling_rate", 16000 }, { "num_mel_bins", 80 }, { "snip_edges", false } };
    const Audio audio{ std::vector<float>(6400), 16000 }; // 10 frames of 40 ms
    Task::Options o;
    o.timestamps = Task::Timestamps::word;
    o.language   = "en";
    graphs["decoder_model"] = decoder(true);
    graphs["joint_model"]   = joint(true);
    {
        // Frames 0, 1 and 5 have two tokens each, which is the most; the blank in frame 3 goes on by 2, over " th"
        const auto p   = make(dir / "tdt", config, features, graphs);
        const auto out = p->run(audio, o);
        CHECK(out.text == "one one two two tworeereeree." && out.language == "en" && seen[0] == 44 && seen[1] == 9);
        CHECK(out.chunks.size() == 5 && near(out.chunks.back().start, 0.08) && near(out.chunks.back().end, 0.40));

        for (const auto & [name, index] : std::map<std::string, int64_t>{ { "en-US", 0 }, { "English", 0 }, { "zh", 1 }, { "chinese", 1 }, { "zh_hant", 2 }, { "<|zh|>", 1 }, { "norwegian", 3 }, { "no-Bokm\u00e5l", 3 } }) {
            o.language = name;
            CHECK(p->run(audio, o).language == config["languages"][static_cast<size_t>(index)] && language == index);
        }
        for (const char * name : { "", "zh-TW", "fr", "nonsense" }) {
            o.language = name;
            CHECK_ERROR(p->run(audio, o), "en, zh-Hans, zh-Hant");
        }
        o.language = "en";
        CHECK(p->run(Audio{ std::vector<float>(2000), 16000 }, o).text.empty()); // 12 or 13 frames of the features
        o.chunk_length_s = 5;
        CHECK_ERROR(p->run(Audio{ std::vector<float>(16000 * 6), 16000 }, o), "chunk_length_s");
        o.chunk_length_s = 0;
    }
    // Without durations: a token stays in its frame and a blank goes on by one; and a language for when none is given
    config.erase("durations");
    config["model_type"]       = "zipformer_transducer";
    config["default_language"] = "zh-Hant";
    graphs["decoder_model"]    = decoder(false);
    graphs["joint_model"]      = joint(false);
    o.language                 = "";
    const auto out             = make(dir / "rnnt", config, features, graphs)->run(audio, o);
    CHECK(out.text == "one two three one." && out.language == "zh-Hant" && language == 2 && seen[1] == 0);

    // The options reach the search
    const auto p  = make(dir / "beams", config, features, graphs);
    o.num_beams   = 4;
    o.hotwords       = { "one", "none of its letters" };
    o.hotwords_score = 100;
    CHECK(p->run(audio, o).text.find("one one one") == 0);
    o.num_beams = 1;
    CHECK_ERROR(p->run(audio, o), "num_beams must be more than 1");
}

void test_hotwords() {
    const Hotwords words({ { 1, 2, 3 }, { 2, 4 }, { 5 }, { 1, 2, 3, 6, 7 } }, 2);
    const auto     worth = [&](const std::vector<int64_t> & text) { // what each token got, and the end
        std::vector<float> out;
        Hotwords::State    state = 0;
        for (const int64_t id : text) {
            std::vector<float> scores(9, 10);
            words.add(state, scores.data(), scores.size(), 0);
            CHECK(scores[0] == 10);
            out.push_back(scores[static_cast<size_t>(id)] - 10);
            state = words.next(state, id);
        }
        out.push_back(-words.unfinished(state));
        return out;
    };
    using Out = std::vector<float>;
    CHECK(worth({ 1, 2, 3 }) == Out({ 2, 2, 2, 0 }) && worth({ 5, 5 }) == Out({ 2, 2, 0 }));
    CHECK(worth({ 1, 2, 8 }) == Out({ 2, 2, -4, 0 }) && worth({ 1, 2 }) == Out({ 2, 2, -4 }));
    CHECK(worth({ 1, 2, 4 }) == Out({ 2, 2, 0, 0 }));          // the 2 begins the other phrase
    CHECK(worth({ 1, 1, 2 }) == Out({ 2, 0, 2, -4 }));
    CHECK(worth({ 1, 2, 3, 6, 8 }) == Out({ 2, 2, 2, 2, -2, 0 })); // only what follows the whole phrase is lost
    CHECK(Hotwords().empty() && Hotwords().next(0, 1) == 0 && Hotwords().unfinished(0) == 0);

    std::vector<std::string> asked;
    std::string              letters;
    const auto               ask = [&](const std::string & word) {
        asked.clear();
        Task::Options o;
        o.hotwords = { word };
        make_hotwords(o, [&](const std::string & text) {
            asked.push_back(text);
            return Hotwords::Ids(letters.empty() || text.find(letters) != std::string::npos ? 1 : 0, 1);
        });
        return asked;
    };
    using Texts = std::vector<std::string>;
    CHECK(ask(" bricks ") == Texts({ " bricks", " Bricks" }) && ask("BRICKS") == Texts({ " BRICKS" }) && ask("").empty());
    CHECK(ask("\u00e9t\u00e9") == Texts({ " \u00e9t\u00e9", " \u00c9t\u00e9" }) && ask("\u4eca\u5929") == Texts({ " \u4eca\u5929", "\u4eca\u5929" }));
    letters = "BRICKS";
    CHECK(ask("Bricks").back() == " BRICKS");
    letters = "bricks";
    CHECK(ask("Bricks").back() == " bricks");
}

// Scores that depend on the frame and the last two tokens.
class RandomSteps final : public TransducerSteps {
public:
    RandomSteps(uint32_t seed, size_t durations) : seed_(seed), durations_(durations) {}
    PredictionPtr after(const Prediction & text, int64_t token) override { return std::make_shared<Prediction>(Prediction{ { text.before[1], token }, nullptr, {} }); }
    void          score(size_t frame, const Prediction & text, Scores & out) override {
        std::seed_seq  seeds{ seed_, static_cast<uint32_t>(frame), static_cast<uint32_t>(text.before[0]), static_cast<uint32_t>(text.before[1]) };
        std::mt19937   random(seeds);
        const auto     fill = [&](std::vector<float> & x, size_t n) {
            x.clear();
            for (size_t i = 0; i < n; ++i) x.push_back(static_cast<float>(random() % 4000) / 1000);
        };
        fill(out.tokens, 3);
        fill(out.durations, durations_);
    }

private:
    uint32_t seed_;
    size_t   durations_;
};

// A graph can rule tokens out, so that there are fewer than beams.
void test_ruled_out_tokens() {
    class Steps final : public TransducerSteps {
    public:
        PredictionPtr after(const Prediction &, int64_t token) override {
            CHECK(token == 1);
            return std::make_shared<Prediction>();
        }
        void score(size_t, const Prediction &, Scores & out) override {
            out.tokens    = { 1, 2, -INFINITY, -INFINITY };
            out.durations = { -INFINITY, 1 };
        }
    } steps;
    TransducerBeamSearch s(steps, { 8, 0, { 0, 1 }, 2, {} }, std::make_shared<TransducerSteps::Prediction>());
    std::vector<AlignedSpeechModel::Token> out;
    s.decode(0, 3, { 0, 1, 3 }, out);
    s.finish(out);
    CHECK(out.size() == 2); // 3 ways to it, and only one to 3 tokens
}

// With enough beams the search finds the text that is best over all ways to it.
void test_transducer_beam_search() {
    using Ids                            = std::vector<int64_t>;
    constexpr size_t               kMost = 1, kFrames = 4;
    const AlignedSpeechModel::Clock clock{ 0, 1, 100 };
    const auto                     start = std::make_shared<TransducerSteps::Prediction>(TransducerSteps::Prediction{ { 0, 0 }, nullptr, {} });
    size_t                         changed = 0;
    for (uint32_t seed = 0; seed < 60; ++seed) {
        for (const std::vector<size_t> & durations : { std::vector<size_t>{}, std::vector<size_t>{ 0, 1, 2 } }) {
            for (const bool biased : { false, true }) {
                RandomSteps    steps(seed, durations.size());
                const Hotwords words = biased ? Hotwords({ { 1, 2, 1 }, { 2, 2 } }, 1.5) : Hotwords();
                std::map<Ids, double> all;
                std::function<void(size_t, size_t, Ids, double, Hotwords::State)> visit = [&](size_t t, size_t round, Ids text, double score, Hotwords::State state) {
                    if (t >= kFrames) {
                        all[text] += std::exp(score - words.unfinished(state));
                        return;
                    }
                    if (round > kMost) return visit(t + 1, 0, text, score, state);
                    TransducerSteps::Scores s;
                    const auto              last = [&](size_t back) { return text.size() < back ? int64_t(0) : text[text.size() - back]; };
                    steps.score(t, { { last(2), last(1) }, nullptr, {} }, s);
                    const auto normal = [](std::vector<float> & x) {
                        double sum = 0;
                        for (const float v : x) sum += std::exp(static_cast<double>(v));
                        for (float & v : x) v -= static_cast<float>(std::log(sum));
                    };
                    normal(s.tokens);
                    normal(s.durations);
                    words.add(state, s.tokens.data(), 3, 0);
                    for (int64_t id = 0; id < 3; ++id) {
                        Ids next = text;
                        if (id) next.push_back(id);
                        const auto to = id ? words.next(state, id) : state;
                        for (size_t d = 0; d < std::max<size_t>(1, durations.size()); ++d) {
                            const size_t go = durations.empty() ? 1 : durations[d];
                            if (id == 0 && go == 0) continue;
                            visit(t + go, go ? 0 : round + 1, next, score + s.tokens[static_cast<size_t>(id)] + (durations.empty() ? 0 : s.durations[d]), to);
                        }
                    }
                };
                visit(0, 0, {}, 0, 0);
                const Ids best = std::max_element(all.begin(), all.end(), [](const auto & a, const auto & b) { return a.second < b.second; })->first;

                const auto search = [&](size_t beams, size_t at_a_time) {
                    TransducerBeamSearch s(steps, { beams, 0, durations, kMost, words }, start);
                    std::vector<AlignedSpeechModel::Token> out;
                    for (size_t t = 0; t < kFrames; t += at_a_time) s.decode(t, std::min(kFrames, t + at_a_time), clock, out);
                    s.finish(out);
                    return out;
                };
                const auto ids = [](const std::vector<AlignedSpeechModel::Token> & tokens) {
                    Ids out;
                    for (const auto & t : tokens) out.push_back(t.id);
                    return out;
                };
                CHECK(ids(search(5000, kFrames)) == best);
                changed += ids(search(1, kFrames)) != best;
                // In parts it is the same, with few beams too.
                const auto whole = search(3, kFrames), parts = search(3, 1);
                CHECK(ids(whole) == ids(parts));
                for (size_t i = 0; i < whole.size(); ++i) CHECK(whole[i].start == parts[i].start && whole[i].end == parts[i].end && (i == 0 || whole[i].start >= whole[i - 1].start));
            }
        }
    }
    CHECK(changed > 40);
}

// Whisper with fixed shapes and whole numbers, as for NPUs: 8 places, of which the newest token has the last one. The
// decoder says number `position` of the script, if its cache and its mask are right. Only the graphs say all of this.
void test_static_whisper(const fs::path & dir) {
    constexpr int                N = 8, V = 40;
    const Quantization           cross{ 0.5f, 128 }, self{ 1, 100 };
    std::vector<int>             script;
    size_t                       encoded = 0, steps = 0;
    std::map<std::string, Graph> graphs;
    graphs["encoder_model"] = { { info("input_features", DType::u16, { 1, 80, 4 }, Quantization{ 0.001f, 30000 }) }, { info("k_cache_cross_0", DType::u8, { 1 }, cross), info("v_cache_cross_0", DType::u8, { 1 }, cross) }, [&](const ValueMap &) {
        ++encoded;
        const auto x = make_value(Tensor::from<uint8_t>(DType::u8, { 1 }, { 7 }));
        return ValueMap{ { "k_cache_cross_0", x }, { "v_cache_cross_0", x } };
    } };
    const Shape keys{ 1, 1, 1, N - 1 }, values{ 1, 1, N - 1, 1 };
    graphs["decoder_model_merged"] = { { info("input_ids", DType::i32, { 1, 1 }), info("position_ids", DType::i32, { 1 }), info("attention_mask", DType::u16, { 1, 1, 1, N }, Quantization{ 100.0f / 65535, 65535 }),
                                         info("k_cache_cross_0", DType::u8, { 1 }, cross), info("v_cache_cross_0", DType::u8, { 1 }, cross), info("k_cache_self_0_in", DType::u8, keys, self), info("v_cache_self_0_in", DType::u8, values, self) },
                                       { info("logits", DType::u16, { 1, V, 1, 1 }, Quantization{ 0.01f, 1000 }), info("k_cache_self_0_out", DType::u8, keys, self), info("v_cache_self_0_out", DType::u8, values, self) }, [&](const ValueMap & in) {
        ++steps;
        const int    at = in.at("position_ids")->to_cpu().as<int32_t>()[0], id = in.at("input_ids")->to_cpu().as<int32_t>()[0];
        const Tensor mask = in.at("attention_mask")->to_cpu(), k = in.at("k_cache_self_0_in")->to_cpu(), v = in.at("v_cache_self_0_in")->to_cpu();
        Tensor       out_k(DType::u8, k.shape()), out_v(DType::u8, v.shape()), logits(DType::u16, { 1, V, 1, 1 });
        CHECK(in.at("k_cache_cross_0")->to_cpu().as<uint8_t>()[0] == 7 && at < N);
        for (int i = 0; i < N; ++i) CHECK(mask.as<uint16_t>()[i] == (i >= N - 1 - at ? 65535 : 0));
        for (int i = 0; i < N - 1; ++i) {
            const int token = i - (N - 1 - at); // which token of the script is in this place
            CHECK(k.as<uint8_t>()[i] == (token >= 0 ? script[static_cast<size_t>(token)] + 100 : 100) && v.as<uint8_t>()[i] == k.as<uint8_t>()[i]);
            out_k.as<uint8_t>()[i] = out_v.as<uint8_t>()[i] = static_cast<uint8_t>(i + 1 < N - 1 ? k.as<uint8_t>()[i + 1] : id + 100);
        }
        CHECK(id == script[static_cast<size_t>(at)]);
        for (int i = 0; i < V; ++i) logits.as<uint16_t>()[i] = 900;
        logits.as<uint16_t>()[script[static_cast<size_t>(at) + 1]] = 5000;
        return ValueMap{ { "logits", make_value(logits) }, { "k_cache_self_0_out", make_value(out_k) }, { "v_cache_self_0_out", make_value(out_v) } };
    } };

    // The tokens: text, special ones, and timestamps from 30 on
    json vocab, added = json::array();
    const std::vector<std::string> words{ "\u0120one", "\u0120two", "\u0120three", "." }, special{ "<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|de|>", "<|translate|>", "<|transcribe|>", "<|notimestamps|>" };
    for (size_t i = 0; i < words.size(); ++i) vocab[words[i]] = i;
    const auto add = [&](size_t id, const std::string & text, bool is_special) { added.push_back({ { "id", id }, { "content", text }, { "special", is_special } }); };
    for (size_t i = 0; i < special.size(); ++i) add(23 + i, special[i], true);
    for (int i = 0; i < 10; ++i) add(30 + static_cast<size_t>(i), "<|0.0" + std::to_string(i) + "|>", false);
    write(dir / "tokenizer.json", json{ { "added_tokens", added }, { "pre_tokenizer", { { "type", "ByteLevel" }, { "add_prefix_space", false } } }, { "decoder", { { "type", "ByteLevel" } } }, { "model", { { "type", "BPE" }, { "vocab", vocab }, { "merges", json::array() } } } }.dump());
    write(dir / "generation_config.json", json{ { "decoder_start_token_id", 24 }, { "eos_token_id", 23 }, { "no_timestamps_token_id", 29 }, { "is_multilingual", true }, { "lang_to_id", { { "<|en|>", 25 }, { "<|de|>", 26 } } }, { "task_to_id", { { "translate", 27 }, { "transcribe", 28 } } }, { "max_length", 448 } }.dump());
    write(dir / "preprocessor_config.json", json{ { "feature_extractor_type", "WhisperFeatureExtractor" }, { "feature_size", 80 }, { "hop_length", 160 }, { "n_fft", 400 }, { "n_samples", 640 }, { "nb_max_frames", 4 }, { "sampling_rate", 16000 } }.dump());
    write(dir / "config.json", json{ { "model_type", "whisper_static" }, { "max_source_positions", 2 } }.dump());
    for (const char * f : { "encoder_model", "decoder_model_merged" }) write(dir / "onnx" / (std::string(f) + ".onnx"), "");
    backend->graphs = graphs;
    const auto  p = pipeline<Task>(dir, backend);
    const Audio audio{ std::vector<float>(640, 0.1f), 16000 };

    // The language is what follows the first token, and the token is not run again.
    script         = { 24, 26, 28, 29, 0, 1, 3, 23 };
    auto       out = p->run(audio);
    CHECK(out.text == "one two." && out.language == "de" && out.finish == FinishReason::stop && encoded == 1 && steps == 7);
    Task::Options o;
    o.language = "English";
    o.task     = "translate";
    script     = { 24, 25, 27, 29, 2, 2, 2, 2, 2, 2 }; // more than there is room for
    out        = p->run(audio, o);
    CHECK(out.text == "three three three three" && out.language == "en" && out.finish == FinishReason::length);
    o.timestamps = Task::Timestamps::segment;
    script       = { 24, 25, 27, 30, 0, 31, 23 };
    out          = p->run(audio, o);
    CHECK(out.text == "one" && out.chunks.size() == 1 && near(out.chunks[0].start, 0) && near(out.chunks[0].end, 0.02));
    o.timestamps = Task::Timestamps::word;
    CHECK_ERROR(p->run(audio, o), "alignment_heads");
    o.timestamps = Task::Timestamps::none;

    // The graph says that only a StaticCache works, also to those who choose one, and the numbers stay as they are.
    const Decoder  decoder(std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", std::make_shared<FakeSession>(graphs["decoder_model_merged"]) } }), json::object());
    const auto     heard = make_value(Tensor::from<uint8_t>(DType::u8, { 1 }, { 7 }));
    const ValueMap context{ { "k_cache_cross_0", heard }, { "v_cache_cross_0", heard } };
    script = { 24, 26, 28, 29, 0, 1, 3, 23 };
    GenerationOptions g;
    g.eos_token_id   = { 23 };
    g.max_new_tokens = 20;
    DynamicCache grows;
    CHECK_ERROR(generate(decoder, { { 24, 26, 28, 29 } }, g, nullptr, nullptr, &grows, context), "needs a StaticCache");
    StaticCache  all, some(6), more(N + 1);
    CHECK((generate(decoder, { { 24, 26, 28, 29 } }, g, nullptr, nullptr, &all, context).at(0).ids == std::vector<int64_t>{ 0, 1, 3 }));
    CHECK((generate(decoder, { { 24, 26, 28, 29 } }, g, nullptr, nullptr, &some, context).at(0).ids == std::vector<int64_t>{ 0, 1 }));
    CHECK_ERROR(generate(decoder, { { 24, 26, 28, 29 } }, g, nullptr, nullptr, &more, context), "takes only 8");

    // A cache that means something else as an input than as an output cannot be fed back.
    backend->graphs["decoder_model_merged"].outputs[1].quantization = cross;
    CHECK_ERROR(pipeline<Task>(dir, backend), "'k_cache_self_0_in' has another scale");
    o.language = "fr";
    CHECK_ERROR(p->run(audio, o), "does not know the language 'fr'");
}

void test_utils() {
    CHECK(starts_with("past.0", "past") && starts_with("a", "") && !starts_with("pa", "past"));
    CHECK(ends_with("x_in", "_in") && !ends_with("in", "_in"));
    std::string s = "model_q4";
    CHECK(remove_suffix(s, "_q4") && s == "model" && !remove_suffix(s, "_q4") && s == "model");
    CHECK(trim(" \ta b\r\n") == "a b" && trim_left(" a ") == "a " && trim("").empty() && trim(" \n ").empty());
    CHECK(replace_text("aXbX", "X", "XX") == "aXXbXX" && replace_text("a", "", "b") == "a");
    CHECK(tag_name("<|en|>") == "en" && !tag_name("<||>") && !tag_name("<|en") && !tag_name("en"));
    std::string list;
    for (const char * item : { "a", "b" }) add_to_list(list, item);
    CHECK(list == "a, b");

    const json config = { { "text", "x" }, { "null", nullptr }, { "number", 3 }, { "real", 1.5 }, { "yes", true }, { "object", { { "a", 1 } } } };
    CHECK(string_or(config, "text") == "x" && string_or(config, "null", "y") == "y" && string_or(config, "number").empty() && string_or(nullptr, "text").empty());
    CHECK(find_integer(config, { "absent", "null", "real", "number" }) == 3 && !find_integer(config, { "real" }));
    CHECK(bool_or(config, "yes", false) && bool_or(config, "null", true) && !bool_or(config, "number", false));
    CHECK(find_object(config, "object")->at("a") == 1 && !find_object(config, "text") && !find_object(config, "absent"));

    Tensor part;
    {
        const Tensor all = Tensor::from<uint16_t>(DType::u16, { 2, 3 }, { 1, 2, 3, 4, 5, 6 });
        part             = view(all, { 1, 3 }, 3);
        CHECK(part.data() == all.as<uint16_t>() + 3);
    }
    CHECK(part.shape() == (Shape{ 1, 3 }) && part.as<uint16_t>()[0] == 4 && part.as<uint16_t>()[2] == 6); // outlives `all`
}

// All architectures that have an implementation have only one.
void test_matching(const fs::path & dir) {
    const auto matches = [&](const char * type, const char * architecture, const std::vector<const char *> & graphs) {
        const fs::path model = dir / (std::string(type) + architecture);
        write(model / "config.json", json{ { "model_type", type }, { "architectures", { architecture } } }.dump());
        for (const char * g : graphs) write(model / "onnx" / (std::string(g) + ".onnx"), "");
        const auto         registry = std::make_shared<const Registry>(Registry::builtin());
        const ModelContext context(open_model(model), backend, {}, registry);
        // One model for the task, and one pipeline for the model
        CHECK(registry->matching<Task>(context).size() == registry->matching<AlignedSpeechModel>(context).size() + registry->matching<SpeechSeq2SeqModel>(context).size());
        return registry->matching<Task>(context).size();
    };
    CHECK(matches("whisper", "WhisperForConditionalGeneration", { "encoder_model", "decoder_model_merged" }) == 1);
    CHECK(matches("whisper_static", "WhisperForConditionalGeneration", { "encoder_model", "decoder_model_merged" }) == 1);
    CHECK(matches("moonshine", "MoonshineForConditionalGeneration", { "encoder_model", "decoder_model_merged" }) == 1);
    CHECK(matches("parakeet_ctc", "ParakeetForCTC", { "model" }) == 1);
    CHECK(matches("parakeet_tdt", "ParakeetForTDT", { "encoder_model", "decoder_model", "joint_model" }) == 1);
    CHECK(matches("zipformer_transducer", "ZipformerForTransducer", { "encoder_model", "decoder_model", "joint_model" }) == 1);
    CHECK(matches("zipformer_tdt", "ZipformerForTDT", { "encoder_model", "decoder_model", "joint_model" }) == 1);
    CHECK(matches("zapformer_tdt", "ZapformerForTDT", { "encoder_model", "decoder_model", "joint_model" }) == 1);
    CHECK(matches("sensevoice", "SenseVoiceModel", { "model" }) == 1);
    CHECK(matches("wav2vec2", "Wav2Vec2ForCTC", { "model" }) == 1);
    CHECK(matches("wavlm", "WavLMForCTC", { "model" }) == 1);
    CHECK(matches("wav2vec2", "Wav2Vec2ForSequenceClassification", { "model" }) == 0);
    CHECK(matches("bert", "BertModel", { "model" }) == 0);
}

template <typename T> void test_quantize() {
    std::vector<float> x;
    for (int i = -4000; i <= 4000; ++i) x.push_back(static_cast<float>(i) * 0.037f);
    for (const float odd : { 1e9f, -1e9f, INFINITY, -INFINITY }) x.push_back(odd);
    std::vector<T>     q(x.size());
    std::vector<float> back(x.size());
    using Limits = std::numeric_limits<T>;
    for (const Quantization how : { Quantization{ 0.5f, 3 }, Quantization{ 100.0f / 65535, static_cast<float>(Limits::max()) }, Quantization{ 0.01f, static_cast<float>(Limits::min()) } }) {
        math::quantize(x.data(), x.size(), how.scale, how.zero_point, q.data());
        math::dequantize(q.data(), q.size(), how.scale, how.zero_point, back.data());
        for (size_t i = 0; i < x.size(); ++i) {
            const double exact = std::clamp(static_cast<double>(x[i]) / how.scale + how.zero_point, static_cast<double>(Limits::min()), static_cast<double>(Limits::max()));
            CHECK(std::abs(q[i] - exact) <= 0.51 && back[i] == (static_cast<float>(q[i]) - how.zero_point) * how.scale);
        }
    }
}

void test_half() {
    // Every half and the points between two of them
    const auto value = [](uint32_t h) { return h < 0x400 ? std::ldexp(static_cast<double>(h), -24) : std::ldexp(static_cast<double>(1024 + (h & 1023)), static_cast<int>(h >> 10) - 25); };
    for (uint32_t h = 0; h < 0x7bff; ++h) {
        const double low = value(h), high = value(h + 1), middle = (low + high) / 2;
        const float  x[] = { static_cast<float>(low), -static_cast<float>(low), static_cast<float>(middle), std::nextafter(static_cast<float>(middle), 0.0f), std::nextafter(static_cast<float>(middle), 1e9f) };
        uint16_t     out[5];
        math::float_to_half(x, 5, out);
        CHECK(out[0] == h && out[1] == (h | 0x8000) && out[2] == h + (h & 1) && out[3] == h && out[4] == h + 1);
    }
    const float x[] = { 65504, 65519, 65520, INFINITY, -INFINITY, 1e-9f };
    uint16_t    out[6];
    math::float_to_half(x, 6, out);
    CHECK(out[0] == 0x7bff && out[1] == 0x7bff && out[2] == 0x7c00 && out[3] == 0x7c00 && out[4] == 0xfc00 && out[5] == 0);
}

} // namespace

int main() {
    test_utils();
    TempDir tmp;
    test_ctc(tmp.path / "ctc");
    test_sensevoice(tmp.path / "sensevoice");
    test_tdt(tmp.path / "tdt");
    test_zipformer(tmp.path / "zipformer");
    test_offline_transducer(tmp.path / "offline_transducer");
    test_hotwords();
    test_ruled_out_tokens();
    test_transducer_beam_search();
    test_static_whisper(tmp.path / "whisper");
    test_matching(tmp.path / "matching");
    test_quantize<uint8_t>();
    test_quantize<int8_t>();
    test_quantize<uint16_t>();
    test_quantize<int16_t>();
    test_half();
    std::puts("ok");
}
