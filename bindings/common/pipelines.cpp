#include "pipelines.h"

#include "transformers/error.h"
#include "transformers/model.h"
#include "transformers/voices.h"

#include <algorithm>
#include <type_traits>
#include <utility>

namespace transformers::bindings {

namespace {

using json = nlohmann::json;

// What a pipeline keeps from one call to the next
struct Kept {
    std::shared_ptr<DecoderCache> cache;
};

// What the JSON of one call can refer to
struct Call {
    Objects & objects;
    Kept &    kept;
    int       sampling_rate; // of the model, for files

    const Voices * voices       = nullptr; // for text to audio
    int            speaker_rate = 0;
};

template <class T> void set(const json & options, const char * key, T & field) {
    if (const auto it = options.find(key); it != options.end() && !it->is_null()) it->get_to(field);
}

template <class T> void set_one_of(const json & options, const char * key, T & field, const std::map<std::string, T> & names) {
    const auto it = options.find(key);
    if (it == options.end() || it->is_null()) return;
    const auto found = it->is_string() ? names.find(it->get<std::string>()) : names.end();
    if (found == names.end()) throw Error(std::string("unknown '") + key + "': " + it->dump());
    field = found->second;
}

// ---- inputs

ChatOptions chat_options(const Ordered & j) {
    ChatOptions out;
    const auto  text = [&](const char * key, std::string & field) {
        if (const auto it = j.find(key); it != j.end() && !it->is_null()) field = it->is_string() ? it->get<std::string>() : it->dump();
    };
    text("tools", out.tools);
    text("documents", out.documents);
    text("variables", out.variables);
    text("chat_template", out.chat_template);
    out.add_generation_prompt  = j.value("add_generation_prompt", false);
    out.continue_final_message = j.value("continue_final_message", false);
    return out;
}

template <class T> std::vector<T> read_data(const Ordered & data, const Call & call) {
    const auto     bytes = data.at("size").get<uint64_t>();
    const BlobPtr  blob  = call.objects.read(data);
    std::vector<T> out(static_cast<size_t>(bytes / sizeof(T)));
    if (!out.empty()) blob->read(0, out.data(), out.size() * sizeof(T));
    return out;
}

void from(const Ordered & j, std::string & out, const Call &) { j.get_to(out); }

void from(const Ordered & j, TextInput & out, const Call &) {
    out.text = (j.is_string() ? j : j.at("text")).get<std::string>();
    if (j.contains("text_pair")) out.pair = j["text_pair"].get<std::string>();
}

void from(const Ordered & j, Image & out, const Call & call) {
    if (j.contains("$file")) {
        out = call.objects.image_file(j);
        return;
    }
    j.at("width").get_to(out.width);
    j.at("height").get_to(out.height);
    out.pixels        = read_data<uint8_t>(j.at("data"), call);
    const auto pixels = static_cast<size_t>(std::max(out.width, 0)) * static_cast<size_t>(std::max(out.height, 0));
    out.channels      = pixels ? static_cast<int>(out.pixels.size() / pixels) : 0;
    if ((out.channels != 1 && out.channels != 3 && out.channels != 4) || out.pixels.size() != pixels * static_cast<size_t>(out.channels)) throw Error("the data of the image does not fit to its size");
}

void from(const Ordered & j, Audio & out, const Call & call) {
    if (j.contains("$file")) {
        out = call.objects.audio_file(j, j.value("sampling_rate", call.sampling_rate));
        return;
    }
    out.samples = read_data<float>(j.at("data"), call);
    j.at("sampling_rate").get_to(out.sampling_rate);
}

void from(const Ordered & j, QuestionAnswering::Input & out, const Call &) {
    j.at("question").get_to(out.question);
    j.at("context").get_to(out.context);
}

void from(const Ordered & j, DocumentQuestionAnswering::Input & out, const Call & call) {
    from(j.at("image"), out.image, call);
    j.at("question").get_to(out.question);
}

// A text, a chat, or {"messages": chat, "tools": [...]} with what else ChatOptions has
void from(const Ordered & j, Prompt & out, const Call &) {
    if (j.is_string()) out = Prompt(j.get<std::string>());
    else if (j.is_object() && !j.contains("messages")) out = Prompt(j.at("text").get<std::string>());
    else out = j.is_array() ? Prompt::chat(j.dump()) : Prompt::chat(j["messages"].dump(), chat_options(j));
}

void from(const Ordered & j, ImageTextToText::Input & out, const Call & call) {
    from(j, out.prompt, call);
    if (!j.is_object()) return;
    for (const auto & image : j.value("images", Ordered::array())) from(image, out.images.emplace_back(), call);
    for (const auto & audio : j.value("audios", Ordered::array())) from(audio, out.audios.emplace_back(), call);
}

void from(const Ordered & j, Decision::Input & out, const Call &) { out = Decision::Input::from_json(j.dump()); }

template <class Input> Input input_of(const Ordered & j, const Call & call) {
    if constexpr (std::is_same_v<Input, Prompt> || std::is_same_v<Input, TextInput>) {
        Input out("");
        from(j, out, call);
        return out;
    } else if constexpr (std::is_same_v<Input, ImageTextToText::Input>) {
        Input out{ Prompt(""), {}, {} };
        from(j, out, call);
        return out;
    } else {
        Input out;
        from(j, out, call);
        return out;
    }
}

// ---- options

void options_of(const json &, const Call &, BackgroundRemoval::Options &) {}
void options_of(const json & j, const Call &, GenerationOptions & o) { o = GenerationOptions::from_json(j); }
void options_of(const json & j, const Call &, FeatureExtraction::Options & o) {
    using P = FeatureExtraction::Pooling;
    set_one_of<P>(j, "pooling", o.pooling, { { "none", P::none }, { "mean", P::mean }, { "cls", P::cls }, { "last_token", P::last_token } });
    set(j, "normalize", o.normalize);
}
void options_of(const json & j, const Call &, TextClassification::Options & o) { set(j, "top_k", o.top_k); }
void options_of(const json & j, const Call &, TokenClassification::Options & o) {
    using A = TokenClassification::Aggregation;
    set_one_of<A>(j, "aggregation_strategy", o.aggregation, { { "none", A::none }, { "simple", A::simple }, { "first", A::first }, { "average", A::average }, { "max", A::max } });
    set(j, "ignore_labels", o.ignore_labels);
    set(j, "stride", o.stride);
}
void options_of(const json & j, const Call &, QuestionAnswering::Options & o) {
    set(j, "top_k", o.top_k);
    set(j, "max_answer_len", o.max_answer_length);
    set(j, "handle_impossible_answer", o.impossible_answer);
    set(j, "align_to_words", o.align_to_words);
    set(j, "max_seq_len", o.max_length);
    set(j, "doc_stride", o.stride);
}
void options_of(const json & j, const Call &, FillMask::Options & o) {
    set(j, "top_k", o.top_k);
    set(j, "targets", o.targets);
}
template <class O> void zero_shot(const json & j, O & o) {
    set(j, "candidate_labels", o.labels);
    set(j, "hypothesis_template", o.hypothesis_template);
}
void options_of(const json & j, const Call &, ZeroShotClassification::Options & o) {
    zero_shot(j, o);
    set(j, "multi_label", o.multi_label);
}
void options_of(const json & j, const Call &, ZeroShotImageClassification::Options & o) { zero_shot(j, o); }
void options_of(const json & j, const Call &, ZeroShotAudioClassification::Options & o) { zero_shot(j, o); }
void options_of(const json & j, const Call & call, TextGeneration::Options & o) {
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    set(j, "stop_strings", o.stop_strings);
    set(j, "response_template", o.response_template);
    if (const int callback = j.value("on_text", 0)) o.on_token = [callback, &objects = call.objects](const TextGeneration::Token & t) { return t.text.empty() || objects.on_text(callback, t.input, t.text); };
    if (j.value("reuse_cache", false)) {
        if (!call.kept.cache) call.kept.cache = std::make_shared<DecoderCache>();
        o.cache = call.kept.cache;
    }
}
void options_of(const json & j, const Call & call, AnyToAny::Options & o) {
    options_of(j, call, static_cast<TextGeneration::Options &>(o));
    set_one_of<Modality>(j, "generation_mode", o.output, { { "text", Modality::text }, { "image", Modality::image }, { "audio", Modality::audio } });
}
template <class O> void on_text(const json & j, const Call & call, O & o) {
    if (const int callback = j.value("on_text", 0)) o.on_text = [callback, &objects = call.objects](size_t input, const std::string & text) { return objects.on_text(callback, input, text); };
}
void options_of(const json & j, const Call & call, Text2TextGeneration::Options & o) {
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    on_text(j, call, o);
}
void options_of(const json & j, const Call & call, Translation::Options & o) {
    options_of(j, call, static_cast<Text2TextGeneration::Options &>(o));
    set(j, "src_lang", o.source_language);
    set(j, "tgt_lang", o.target_language);
}
void options_of(const json & j, const Call & call, AutomaticSpeechRecognition::Options & o) {
    using T = AutomaticSpeechRecognition::Timestamps;
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    on_text(j, call, o);
    set(j, "language", o.language);
    set(j, "task", o.task);
    set(j, "hotwords", o.hotwords);
    set(j, "hotwords_score", o.hotwords_score);
    set(j, "chunk_length_s", o.chunk_length_s);
    if (const auto it = j.find("stride_length_s"); it != j.end() && it->is_number()) o.stride_length_s = it->get<double>();
    if (const auto it = j.find("return_timestamps"); it != j.end() && it->is_boolean()) o.timestamps = it->get<bool>() ? T::segment : T::none;
    else set_one_of<T>(j, "return_timestamps", o.timestamps, { { "segment", T::segment }, { "word", T::word } });
}
void read_vad_options(const json & j, VoiceActivityDetection::Options & o) {
    set(j, "threshold", o.threshold);
    set(j, "min_speech_duration", o.min_speech_duration);
    set(j, "min_silence_duration", o.min_silence_duration);
    set(j, "max_speech_duration", o.max_speech_duration);
    set(j, "speech_pad", o.speech_pad);
}
void options_of(const json & j, const Call &, VoiceActivityDetection::Options & o) { read_vad_options(j, o); }
void options_of(const json & j, const Call &, AudioClassification::Options & o) {
    set(j, "top_k", o.top_k);
    set(j, "multi_label", o.multi_label);
}
void options_of(const json & j, const Call & call, TextToAudio::Options & o) {
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    if (const auto it = j.find("speaker_embeddings"); it != j.end() && !it->is_null()) o.speaker_embeddings = read_data<float>(*it, call);
    if (const auto it = j.find("speaker_audio"); it != j.end() && !it->is_null()) from(Ordered(*it), o.speaker_audio.emplace(), Call{ call.objects, call.kept, call.speaker_rate ? call.speaker_rate : call.sampling_rate });
    if (const auto it = j.find("speaker"); it != j.end() && !it->is_null()) {
        BlobPtr file;
        if (it->contains("$data")) file = call.objects.read(*it);
        else if (it->contains("$file")) file = call.objects.file(*it);
        char first = 0;
        if (file && file->size()) file->read(0, &first, 1);
        if (!file) o.speaker = *it;
        else if (first == '{') o.speaker = json::parse(file->text()); // of OuteTTS
        else o.prepared_speaker = Speaker::load(file);
    }
    if (const auto it = j.find("voice"); it != j.end() && !it->is_null()) {
        call.voices->choose(it->get<std::string>(), o, call.speaker_rate, [&](std::string_view file, int rate) { return call.objects.decode_audio(file, rate); });
    }
    // Made before the call: {"<text>": "<phonemes>"} for each text that the model asks for
    if (const auto it = j.find("phonemes"); it != j.end() && it->is_object()) {
        o.phonemize = [known = it->get<std::map<std::string, std::string>>()](const std::string & text) {
            const auto found = known.find(text);
            if (found == known.end()) throw Error("`phonemes` has nothing for '" + text + "'");
            return found->second;
        };
    }
    set(j, "exaggeration", o.exaggeration);
    set(j, "num_inference_steps", o.num_inference_steps);
    for (const auto & [key, field] : { std::pair{ "speed", &o.speed }, std::pair{ "guidance_scale", &o.guidance_scale } }) {
        if (const auto it = j.find(key); it != j.end() && it->is_number()) *field = it->get<double>();
    }
}
void options_of(const json & j, const Call &, ImageClassification::Options & o) { set(j, "top_k", o.top_k); }
void options_of(const json & j, const Call &, ImageFeatureExtraction::Options & o) { set(j, "pool", o.pool); }
void options_of(const json & j, const Call &, ObjectDetection::Options & o) { set(j, "threshold", o.threshold); }
void options_of(const json & j, const Call &, ZeroShotObjectDetection::Options & o) {
    set(j, "candidate_labels", o.labels);
    set(j, "threshold", o.threshold);
    set(j, "top_k", o.top_k);
}
void options_of(const json & j, const Call &, ImageSegmentation::Options & o) {
    using S = ImageSegmentation::Subtask;
    set_one_of<S>(j, "subtask", o.subtask, { { "semantic", S::semantic }, { "panoptic", S::panoptic } });
    set(j, "threshold", o.threshold);
    set(j, "mask_threshold", o.mask_threshold);
    set(j, "overlap_mask_area_threshold", o.overlap_mask_area_threshold);
    set(j, "labels_to_fuse", o.labels_to_fuse);
}
void options_of(const json &, const Call &, DepthEstimation::Options &) {}
void options_of(const json &, const Call &, ImageToImage::Options &) {}
void options_of(const json &, const Call &, Decision::Options &) {}

// The rate that the model wants audio in
int sampling_rate_of(const ModelSource & model) {
    for (const char * file : { "preprocessor_config.json", "processor_config.json" }) {
        const json config = read_json(model, file);
        for (const char * part : { "", "feature_extractor", "audio_processor" }) {
            const json & c = *part && config.contains(part) ? config[part] : config;
            if (c.is_object() && c.contains("sampling_rate") && c["sampling_rate"].is_number_integer()) return c["sampling_rate"].get<int>();
        }
    }
    return 16000;
}

// ---- outputs

json to_json(const Tensor & t, Objects & objects) { return objects.write(t); }
json to_json(const Image & i, Objects & objects) { return { { "width", i.width }, { "height", i.height }, { "channels", i.channels }, { "data", objects.write(DType::u8, i.pixels.data(), i.pixels.size()) } }; }
json to_json(const Audio & a, Objects & objects) { return { { "data", objects.write(DType::f32, a.samples.data(), a.samples.size()) }, { "sampling_rate", a.sampling_rate } }; }
json to_json(const Label & l, Objects &) { return { { "label", l.label }, { "score", l.score } }; }
json to_json(const Detection & d, Objects &) { return { { "label", d.label }, { "score", d.score }, { "box", { { "xmin", d.box.xmin }, { "ymin", d.box.ymin }, { "xmax", d.box.xmax }, { "ymax", d.box.ymax } } } }; }
json to_json(const TokenClassification::Entity & e, Objects &) { return { { "label", e.label }, { "score", e.score }, { "word", e.word }, { "start", e.start }, { "end", e.end } }; }
json to_json(const QuestionAnswering::Answer & a, Objects &) { return { { "answer", a.text }, { "score", a.score }, { "start", a.start }, { "end", a.end } }; }
json to_json(const FillMask::Candidate & c, Objects &) { return { { "token", c.id }, { "token_str", c.token }, { "score", c.score }, { "sequence", c.text } }; }
json to_json(const ImageSegmentation::Segment & s, Objects & objects) { return { { "label", s.label }, { "score", s.score ? json(*s.score) : json() }, { "mask", to_json(s.mask, objects) } }; }
json to_json(const DepthEstimation::Output & d, Objects & objects) { return { { "predicted_depth", to_json(d.depth, objects) }, { "depth", to_json(d.image, objects) } }; }
json to_json(const DocumentQuestionAnswering::Output & d, Objects &) { return { { "answer", d.answer } }; }
json to_json(const Text2TextGeneration::Output & r, Objects &) { return { { "text", r.text } }; }

const char * finish_name(FinishReason reason) { return reason == FinishReason::length ? "length" : reason == FinishReason::cancelled ? "cancelled" : "stop"; }

json to_json(const TextGeneration::Output & r, Objects &) {
    json out{ { "text", r.text }, { "ids", r.ids }, { "prompt_tokens", r.prompt_tokens }, { "finish_reason", finish_name(r.finish) } };
    if (!r.message.empty()) out["message"] = json::parse(r.message);
    if (!r.message_error.empty()) out["message_error"] = r.message_error;
    return out;
}
json to_json(const ImageTextToText::Output & r, Objects & objects) {
    json out = to_json(static_cast<const TextGeneration::Output &>(r), objects);
    for (const auto & region : r.regions) out["regions"].push_back({ { "label", region.label }, { "corners", region.corners } });
    return out;
}
json to_json(const AnyToAny::Output & r, Objects & objects) {
    json out = to_json(static_cast<const ImageTextToText::Output &>(r), objects);
    for (const auto & image : r.images) out["images"].push_back(to_json(image, objects));
    if (r.audio) out["audio"] = to_json(*r.audio, objects);
    return out;
}
json to_json(const AutomaticSpeechRecognition::Output & r, Objects &) {
    json out{ { "text", r.text }, { "finish_reason", finish_name(r.finish) } };
    if (!r.language.empty()) out["language"] = r.language;
    for (const auto & c : r.chunks) out["chunks"].push_back({ { "text", c.text }, { "timestamp", { c.start, c.end } } });
    return out;
}
json to_json(const VoiceActivityDetection::Output & r, Objects & objects) {
    json segments = json::array();
    for (const auto & s : r.segments) segments.push_back({ { "start", s.start }, { "end", s.end } });
    return { { "segments", segments }, { "probabilities", objects.write(DType::f32, r.probabilities.data(), r.probabilities.size()) }, { "frame_length", r.frame_length } };
}
template <class T> json to_json(const std::vector<T> & list, Objects & objects) {
    json out = json::array();
    for (const auto & one : list) out.push_back(to_json(one, objects));
    return out;
}

// ---- tasks

template <class Task> constexpr bool has_cache = std::is_base_of_v<TextGeneration::Options, typename Task::Options>;

template <class Task> class PipelineOf final : public AnyPipeline {
public:
    PipelineOf(ModelSourcePtr model, std::shared_ptr<Backend> backend, const LoadOptions & options) : sampling_rate_(sampling_rate_of(*model)), voices_(voices_of(*model)), pipeline_(pipeline<Task>(std::move(model), std::move(backend), options)) {}

    Ordered run(const Ordered & inputs, const json & given, Objects & objects) override {
        Call call{ objects, kept_, sampling_rate_ };
        if constexpr (std::is_same_v<Task, TextToAudio>) {
            call.voices       = &voices_;
            call.speaker_rate = pipeline_->speaker_sampling_rate();
            if (given.value("create_speaker", false)) return create_speakers(inputs, given, call);
        } else if (given.contains("create_speaker")) {
            throw Error("only text-to-audio has speakers");
        }
        if (given.contains("save_cache") || given.contains("load_cache") || given.contains("clear_cache")) {
            if constexpr (has_cache<Task>) return change_cache(given, objects);
            else throw Error(std::string(Task::name) + " has no cache to keep");
        }
        std::vector<typename Task::Input> in;
        for (const auto & input : inputs) in.push_back(input_of<typename Task::Input>(input, call));
        typename Task::Options options;
        options_of(given, call, options);
        const auto results = pipeline_->run_batch(in, options);
        Ordered    out     = Ordered::array();
        for (size_t i = 0; i < results.size(); ++i) {
            if constexpr (std::is_same_v<Task, Decision>) out.push_back(Ordered::parse(results[i].to_json(in[i])));
            else out.push_back(Ordered(to_json(results[i], objects)));
        }
        if constexpr (has_cache<Task>) {
            if (options.cache && out.size() == 1) out[0]["cached_tokens"] = options.cache->reused();
        }
        return out;
    }

    std::unique_ptr<VoiceActivityDetection::Stream> stream(int sampling_rate, const json & options) override {
        if constexpr (std::is_same_v<Task, VoiceActivityDetection>) return pipeline_->stream(sampling_rate, vad_options(options));
        else return AnyPipeline::stream(sampling_rate, options);
    }

private:
    static Voices voices_of(const ModelSource & model) {
        if constexpr (std::is_same_v<Task, TextToAudio>) return Voices(model);
        else return (void) model, Voices();
    }

    Ordered change_cache(const json & given, Objects & objects) {
        Ordered out = Ordered::array();
        if (given.value("save_cache", false)) {
            if (!kept_.cache) throw Error("there is no cache to save: nothing ran with reuse_cache");
            if (const auto path = given.value("path", std::string()); !path.empty()) {
                kept_.cache->save(std::filesystem::u8path(path));
            } else {
                const std::string bytes = kept_.cache->bytes();
                out.push_back(Ordered(objects.write(DType::u8, bytes.data(), bytes.size())));
            }
        } else if (const auto it = given.find("load_cache"); it != given.end()) {
            BlobPtr file;
            if (it->is_object() && it->contains("$file")) {
                file = objects.file(*it);
            } else if (it->is_object() && it->contains("$data")) {
                // A copy, as the next call reads it, and what is given is only there for this one.
                const auto bytes = std::make_shared<const std::vector<uint8_t>>(read_data<uint8_t>(*it, Call{ objects, kept_, sampling_rate_ }));
                file             = memory_blob(bytes->data(), bytes->size(), bytes);
            } else {
                throw Error("a cache is the bytes or the file of one that was saved");
            }
            kept_.cache = DecoderCache::load(std::move(file));
        } else if (given.value("clear_cache", false)) {
            kept_.cache.reset();
        }
        return out;
    }

    Ordered create_speakers(const Ordered & recordings, const json & given, const Call & call) {
        const auto path = given.value("path", std::string());
        if (!path.empty() && recordings.size() != 1) throw Error("a path is for one speaker");
        Ordered out = Ordered::array();
        for (const auto & recording : recordings) {
            Audio audio;
            from(recording, audio, Call{ call.objects, call.kept, call.speaker_rate ? call.speaker_rate : call.sampling_rate });
            const auto speaker = pipeline_->create_speaker(audio);
            const auto bytes   = speaker->bytes();
            if (!path.empty()) speaker->save(std::filesystem::u8path(path));
            out.push_back(Ordered(call.objects.write(DType::u8, bytes.data(), bytes.size())));
        }
        return out;
    }

    int                             sampling_rate_;
    Voices                          voices_;
    std::unique_ptr<Pipeline<Task>> pipeline_;
    Kept                            kept_;
};

using Factory = std::unique_ptr<AnyPipeline> (*)(ModelSourcePtr, std::shared_ptr<Backend>, const LoadOptions &);

template <class... Tasks> std::map<std::string, Factory> tasks() {
    return { { Tasks::name, [](ModelSourcePtr m, std::shared_ptr<Backend> b, const LoadOptions & o) -> std::unique_ptr<AnyPipeline> { return std::make_unique<PipelineOf<Tasks>>(std::move(m), std::move(b), o); } }... };
}

} // namespace

Image Objects::image_file(const Ordered &) { throw Error("this binding does not read image files: pass { data, width, height }"); }
BlobPtr Objects::file(const Ordered &) { throw Error("this binding does not read files: pass the bytes"); }
Audio Objects::decode_audio(std::string_view, int) { throw Error("this voice is a recording, which this binding does not read: pass { data, sampling_rate } as speaker_audio"); }
Audio Objects::audio_file(const Ordered &, int) { throw Error("this binding does not read audio files: pass { data, sampling_rate }"); }

std::unique_ptr<VoiceActivityDetection::Stream> AnyPipeline::stream(int, const json &) { throw Error("only voice-activity-detection has streams"); }

std::unique_ptr<AnyPipeline> make_pipeline(const std::string & task, ModelSourcePtr model, std::shared_ptr<Backend> backend, const json & options, std::map<std::string, ModelSourcePtr> parts) {
    static const auto known = tasks<FeatureExtraction, TokenClassification, QuestionAnswering, FillMask, ZeroShotClassification, TextClassification, TextGeneration, ImageTextToText, AudioTextToText, AnyToAny,
                                    Text2TextGeneration, Summarization, Translation, AutomaticSpeechRecognition, VoiceActivityDetection, AudioClassification, ZeroShotAudioClassification, Decision, TextToAudio,
                                    ImageClassification, ZeroShotImageClassification, ImageFeatureExtraction, ObjectDetection, ZeroShotObjectDetection, ImageSegmentation, BackgroundRemoval, DepthEstimation,
                                    ImageToImage, ImageToText, DocumentQuestionAnswering>();
    const auto it = known.find(task);
    if (it == known.end()) throw Error("unknown task '" + task + "'");
    LoadOptions load;
    load.session = session_options(options);
    load.parts   = std::move(parts);
    set(options, "dtype", load.dtype);
    set(options, "subfolder", load.subfolder);
    set(options, "graph_dtypes", load.graph_dtypes);
    return it->second(std::move(model), std::move(backend), load);
}

SessionOptions session_options(const json & options) {
    SessionOptions out;
    for (const auto & p : options.value("providers", json::array())) out.providers.push_back({ p.at("name"), p.value("options", std::map<std::string, std::string>()) });
    set(options, "config", out.config);
    set(options, "intra_op_threads", out.intra_op_threads);
    set(options, "accuracy_level", out.accuracy_level);
    set(options, "cache_length", out.cache_length);
    out.context_dir = std::filesystem::u8path(options.value("context_dir", std::string()));
    return out;
}

VoiceActivityDetection::Options vad_options(const json & options) {
    VoiceActivityDetection::Options out;
    read_vad_options(options, out);
    return out;
}

json push_json(VoiceActivityDetection::Stream & stream, const BlobPtr & samples, Objects & objects) {
    using Type = VoiceActivityDetection::Stream::Event::Type;
    std::vector<VoiceActivityDetection::Stream::Event> events;
    if (samples) {
        std::vector<float> audio(static_cast<size_t>(samples->size() / sizeof(float)));
        if (!audio.empty()) samples->read(0, audio.data(), audio.size() * sizeof(float));
        events = stream.push(audio);
    } else {
        events = stream.finish();
    }
    json list = json::array();
    for (const auto & e : events) {
        list.push_back({ { "type", e.type == Type::start ? "start" : e.type == Type::speech ? "speech" : "end" },
                        { "probability", e.probability },
                        { "samples", objects.write(DType::f32, e.samples.data(), e.samples.size()) },
                        { "segment", { { "start", e.segment.start }, { "end", e.segment.end } } } });
    }
    return { { "events", list }, { "speaking", stream.speaking() }, { "time", stream.time() }, { "probability", stream.probability() } };
}

std::string chat_text(const ModelSource & model, const Ordered & chat) {
    const auto tokenizer = load_tokenizer(model);
    return chat.is_array() ? tokenizer->apply_chat_template(chat.dump()) : tokenizer->apply_chat_template(chat.at("messages").dump(), chat_options(chat));
}

} // namespace transformers::bindings
