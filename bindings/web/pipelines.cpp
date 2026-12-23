// The pipelines for transformers.mjs. Inputs, options and outputs are JSON, with the names that transformers uses. What is large
// stays outside: {"$data": id} stands for the bytes of a JavaScript typed array, and {"$tensor": id} for a tensor.
#include "exports.h"
#include "transformers/pipeline.h"

#include <type_traits>

using namespace transformers;
using json    = nlohmann::json;
using Ordered = nlohmann::ordered_json; // decisions show their questions to the model in this order

// clang-format off
EM_JS(int, tfcpp_js_text, (int callback, int input, const char * text), { return Module.tfcpp.get(callback)(UTF8ToString(text), input) !== false; });
// clang-format on

namespace {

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

template <class T> std::vector<T> read_data(const Ordered & data) {
    const auto     bytes = data.at("size").get<uint64_t>();
    const BlobPtr  blob  = web::make_blob(data.at("$data"), bytes);
    std::vector<T> out(static_cast<size_t>(bytes / sizeof(T)));
    if (!out.empty()) blob->read(0, out.data(), out.size() * sizeof(T));
    return out;
}

void from(const Ordered & j, std::string & out) { j.get_to(out); }

void from(const Ordered & j, TextInput & out) {
    out.text = (j.is_string() ? j : j.at("text")).get<std::string>();
    if (j.contains("text_pair")) out.pair = j["text_pair"].get<std::string>();
}

void from(const Ordered & j, Image & out) {
    j.at("width").get_to(out.width);
    j.at("height").get_to(out.height);
    out.pixels        = read_data<uint8_t>(j.at("data"));
    const auto pixels = static_cast<size_t>(std::max(out.width, 0)) * static_cast<size_t>(std::max(out.height, 0));
    out.channels      = pixels ? static_cast<int>(out.pixels.size() / pixels) : 0;
    if ((out.channels != 1 && out.channels != 3 && out.channels != 4) || out.pixels.size() != pixels * static_cast<size_t>(out.channels)) throw Error("the data of the image does not fit to its size");
}

void from(const Ordered & j, Audio & out) {
    out.samples = read_data<float>(j.at("data"));
    j.at("sampling_rate").get_to(out.sampling_rate);
}

void from(const Ordered & j, QuestionAnswering::Input & out) {
    j.at("question").get_to(out.question);
    j.at("context").get_to(out.context);
}

void from(const Ordered & j, DocumentQuestionAnswering::Input & out) {
    from(j.at("image"), out.image);
    j.at("question").get_to(out.question);
}

void from(const Ordered & j, Prompt & out) { out = j.is_string() ? Prompt(j.get<std::string>()) : Prompt::chat(j.dump()); }

void from(const Ordered & j, ImageTextToText::Input & out) {
    if (j.is_string() || j.is_array()) return from(j, out.prompt);
    from(j.contains("messages") ? j["messages"] : j.at("text"), out.prompt);
    for (const auto & image : j.value("images", Ordered::array())) from(image, out.images.emplace_back());
    for (const auto & audio : j.value("audios", Ordered::array())) from(audio, out.audios.emplace_back());
}

void from(const Ordered & j, Decision::Input & out) { out = Decision::Input::from_json(j.dump()); }

template <class Input> Input input_of(const Ordered & j) {
    if constexpr (std::is_same_v<Input, Prompt> || std::is_same_v<Input, TextInput>) {
        Input out("");
        from(j, out);
        return out;
    } else if constexpr (std::is_same_v<Input, ImageTextToText::Input>) {
        Input out{ Prompt(""), {}, {} };
        from(j, out);
        return out;
    } else {
        Input out;
        from(j, out);
        return out;
    }
}

// ---- options

// What a pipeline keeps from one call to the next
struct Kept {
    std::shared_ptr<DecoderCache> cache;
};

void options_of(const json &, Kept &, BackgroundRemoval::Options &) {}
void options_of(const json & j, Kept &, GenerationOptions & o) { o = GenerationOptions::from_json(j); }
void options_of(const json & j, Kept &, FeatureExtraction::Options & o) {
    using P = FeatureExtraction::Pooling;
    set_one_of<P>(j, "pooling", o.pooling, { { "none", P::none }, { "mean", P::mean }, { "cls", P::cls }, { "last_token", P::last_token } });
    set(j, "normalize", o.normalize);
}
void options_of(const json & j, Kept &, TextClassification::Options & o) { set(j, "top_k", o.top_k); }
void options_of(const json & j, Kept &, TokenClassification::Options & o) {
    using A = TokenClassification::Aggregation;
    set_one_of<A>(j, "aggregation_strategy", o.aggregation, { { "none", A::none }, { "simple", A::simple }, { "first", A::first }, { "average", A::average }, { "max", A::max } });
    set(j, "ignore_labels", o.ignore_labels);
    set(j, "stride", o.stride);
}
void options_of(const json & j, Kept &, QuestionAnswering::Options & o) {
    set(j, "top_k", o.top_k);
    set(j, "max_answer_len", o.max_answer_length);
    set(j, "handle_impossible_answer", o.impossible_answer);
    set(j, "align_to_words", o.align_to_words);
    set(j, "max_seq_len", o.max_length);
    set(j, "doc_stride", o.stride);
}
void options_of(const json & j, Kept &, FillMask::Options & o) {
    set(j, "top_k", o.top_k);
    set(j, "targets", o.targets);
}
template <class O> void zero_shot(const json & j, O & o) {
    set(j, "candidate_labels", o.labels);
    set(j, "hypothesis_template", o.hypothesis_template);
}
void options_of(const json & j, Kept &, ZeroShotClassification::Options & o) {
    zero_shot(j, o);
    set(j, "multi_label", o.multi_label);
}
void options_of(const json & j, Kept &, ZeroShotImageClassification::Options & o) { zero_shot(j, o); }
void options_of(const json & j, Kept &, ZeroShotAudioClassification::Options & o) { zero_shot(j, o); }
void options_of(const json & j, Kept & kept, TextGeneration::Options & o) {
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    set(j, "stop_strings", o.stop_strings);
    set(j, "response_template", o.response_template);
    if (const int callback = j.value("on_text", 0)) o.on_token = [callback](const TextGeneration::Token & t) { return t.text.empty() || tfcpp_js_text(callback, static_cast<int>(t.input), t.text.c_str()); };
    if (j.value("reuse_cache", false)) {
        if (!kept.cache) kept.cache = std::make_shared<DecoderCache>();
        o.cache = kept.cache;
    }
}
void options_of(const json & j, Kept & kept, AnyToAny::Options & o) {
    options_of(j, kept, static_cast<TextGeneration::Options &>(o));
    set_one_of<Modality>(j, "generation_mode", o.output, { { "text", Modality::text }, { "image", Modality::image }, { "audio", Modality::audio } });
}
template <class O> void on_text(const json & j, O & o) {
    if (const int callback = j.value("on_text", 0)) o.on_text = [callback](size_t input, const std::string & text) { return tfcpp_js_text(callback, static_cast<int>(input), text.c_str()) != 0; };
}
void options_of(const json & j, Kept &, Text2TextGeneration::Options & o) {
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    on_text(j, o);
}
void options_of(const json & j, Kept & kept, Translation::Options & o) {
    options_of(j, kept, static_cast<Text2TextGeneration::Options &>(o));
    set(j, "src_lang", o.source_language);
    set(j, "tgt_lang", o.target_language);
}
void options_of(const json & j, Kept &, AutomaticSpeechRecognition::Options & o) {
    using T = AutomaticSpeechRecognition::Timestamps;
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    on_text(j, o);
    set(j, "language", o.language);
    set(j, "task", o.task);
    set(j, "chunk_length_s", o.chunk_length_s);
    if (const auto it = j.find("stride_length_s"); it != j.end() && it->is_number()) o.stride_length_s = it->get<double>();
    if (const auto it = j.find("return_timestamps"); it != j.end() && it->is_boolean()) o.timestamps = it->get<bool>() ? T::segment : T::none;
    else set_one_of<T>(j, "return_timestamps", o.timestamps, { { "segment", T::segment }, { "word", T::word } });
}
void options_of(const json & j, Kept &, VoiceActivityDetection::Options & o) {
    set(j, "threshold", o.threshold);
    set(j, "min_speech_duration", o.min_speech_duration);
    set(j, "min_silence_duration", o.min_silence_duration);
    set(j, "max_speech_duration", o.max_speech_duration);
    set(j, "speech_pad", o.speech_pad);
}
void options_of(const json & j, Kept &, AudioClassification::Options & o) {
    set(j, "top_k", o.top_k);
    set(j, "multi_label", o.multi_label);
}
void options_of(const json & j, Kept &, TextToAudio::Options & o) {
    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
    if (const auto it = j.find("speaker_embeddings"); it != j.end()) o.speaker_embeddings = read_data<float>(*it);
    if (const auto it = j.find("speaker_audio"); it != j.end()) from(Ordered(*it), o.speaker_audio.emplace());
    set(j, "speaker", o.speaker);
    set(j, "exaggeration", o.exaggeration);
    set(j, "num_inference_steps", o.num_inference_steps);
    for (const auto & [key, field] : { std::pair{ "speed", &o.speed }, std::pair{ "guidance_scale", &o.guidance_scale } }) {
        if (const auto it = j.find(key); it != j.end() && it->is_number()) *field = it->get<double>();
    }
}
void options_of(const json & j, Kept &, ImageClassification::Options & o) { set(j, "top_k", o.top_k); }
void options_of(const json & j, Kept &, ImageFeatureExtraction::Options & o) { set(j, "pool", o.pool); }
void options_of(const json & j, Kept &, ObjectDetection::Options & o) { set(j, "threshold", o.threshold); }
void options_of(const json & j, Kept &, ZeroShotObjectDetection::Options & o) {
    set(j, "candidate_labels", o.labels);
    set(j, "threshold", o.threshold);
    set(j, "top_k", o.top_k);
}
void options_of(const json & j, Kept &, ImageSegmentation::Options & o) {
    using S = ImageSegmentation::Subtask;
    set_one_of<S>(j, "subtask", o.subtask, { { "semantic", S::semantic }, { "panoptic", S::panoptic } });
    set(j, "threshold", o.threshold);
    set(j, "mask_threshold", o.mask_threshold);
    set(j, "overlap_mask_area_threshold", o.overlap_mask_area_threshold);
    set(j, "labels_to_fuse", o.labels_to_fuse);
}
void options_of(const json &, Kept &, DepthEstimation::Options &) {}
void options_of(const json &, Kept &, ImageToImage::Options &) {}
void options_of(const json &, Kept &, Decision::Options &) {}

// ---- outputs

json data_of(DType dtype, const void * data, size_t count) {
    Tensor t(dtype, { static_cast<int64_t>(count) }, const_cast<void *>(data), nullptr);
    return { { "$data", web::release_id(*make_value(t)) } };
}

json to_json(const std::string & text) { return text; }
json to_json(const Tensor & t) { return { { "$tensor", web::release_id(*make_value(t)) } }; }
json to_json(const Image & i) { return { { "width", i.width }, { "height", i.height }, { "channels", i.channels }, { "data", data_of(DType::u8, i.pixels.data(), i.pixels.size()) } }; }
json to_json(const Audio & a) { return { { "data", data_of(DType::f32, a.samples.data(), a.samples.size()) }, { "sampling_rate", a.sampling_rate } }; }
json to_json(const Label & l) { return { { "label", l.label }, { "score", l.score } }; }
json to_json(const Detection & d) { return { { "label", d.label }, { "score", d.score }, { "box", { { "xmin", d.box.xmin }, { "ymin", d.box.ymin }, { "xmax", d.box.xmax }, { "ymax", d.box.ymax } } } }; }
json to_json(const TokenClassification::Entity & e) { return { { "label", e.label }, { "score", e.score }, { "word", e.word }, { "start", e.start }, { "end", e.end } }; }
json to_json(const QuestionAnswering::Answer & a) { return { { "answer", a.text }, { "score", a.score }, { "start", a.start }, { "end", a.end } }; }
json to_json(const FillMask::Candidate & c) { return { { "token", c.id }, { "token_str", c.token }, { "score", c.score }, { "sequence", c.text } }; }
json to_json(const ImageSegmentation::Segment & s) { return { { "label", s.label }, { "score", s.score ? json(*s.score) : json() }, { "mask", to_json(s.mask) } }; }
json to_json(const DepthEstimation::Output & d) { return { { "predicted_depth", to_json(d.depth) }, { "depth", to_json(d.image) } }; }
json to_json(const DocumentQuestionAnswering::Output & d) { return { { "answer", d.answer } }; }
json to_json(const Text2TextGeneration::Output & r) { return { { "text", r.text } }; }

const char * finish_name(FinishReason reason) { return reason == FinishReason::length ? "length" : "stop"; }

json to_json(const TextGeneration::Output & r) {
    json out{ { "text", r.text }, { "ids", r.ids }, { "prompt_tokens", r.prompt_tokens }, { "finish_reason", finish_name(r.finish) } };
    if (!r.message.empty()) out["message"] = json::parse(r.message);
    if (!r.message_error.empty()) out["message_error"] = r.message_error;
    return out;
}
json to_json(const ImageTextToText::Output & r) {
    json out = to_json(static_cast<const TextGeneration::Output &>(r));
    for (const auto & region : r.regions) out["regions"].push_back({ { "label", region.label }, { "corners", region.corners } });
    return out;
}
json to_json(const AnyToAny::Output & r) {
    json out = to_json(static_cast<const ImageTextToText::Output &>(r));
    for (const auto & image : r.images) out["images"].push_back(to_json(image));
    if (r.audio) out["audio"] = to_json(*r.audio);
    return out;
}
json to_json(const AutomaticSpeechRecognition::Output & r) {
    json out{ { "text", r.text }, { "finish_reason", finish_name(r.finish) } };
    if (!r.language.empty()) out["language"] = r.language;
    for (const auto & c : r.chunks) out["chunks"].push_back({ { "text", c.text }, { "timestamp", { c.start, c.end } } });
    return out;
}
json to_json(const VoiceActivityDetection::Output & r) {
    json segments = json::array();
    for (const auto & s : r.segments) segments.push_back({ { "start", s.start }, { "end", s.end } });
    return { { "segments", segments }, { "probabilities", data_of(DType::f32, r.probabilities.data(), r.probabilities.size()) }, { "frame_length", r.frame_length } };
}
template <class T> json to_json(const std::vector<T> & list) {
    json out = json::array();
    for (const auto & one : list) out.push_back(to_json(one));
    return out;
}

// ---- tasks

struct AnyPipeline {
    virtual ~AnyPipeline()                                          = default;
    virtual json run(const Ordered & inputs, const json & options) = 0;
};

template <class Task> class PipelineOf final : public AnyPipeline {
public:
    PipelineOf(ModelSourcePtr model, std::shared_ptr<Backend> backend, const LoadOptions & options) : pipeline_(pipeline<Task>(std::move(model), std::move(backend), options)) {}

    json run(const Ordered & inputs, const json & given) override {
        std::vector<typename Task::Input> in;
        for (const auto & input : inputs) in.push_back(input_of<typename Task::Input>(input));
        typename Task::Options options;
        options_of(given, kept_, options);
        const auto results = pipeline_->run_batch(in, options);
        json       out     = json::array();
        for (size_t i = 0; i < results.size(); ++i) {
            if constexpr (std::is_same_v<Task, Decision>) out.push_back(json::parse(results[i].to_json(in[i])));
            else out.push_back(to_json(results[i]));
        }
        return out;
    }

private:
    std::unique_ptr<Pipeline<Task>> pipeline_;
    Kept                            kept_;
};

using Factory = std::unique_ptr<AnyPipeline> (*)(ModelSourcePtr, std::shared_ptr<Backend>, const LoadOptions &);

template <class... Tasks> std::map<std::string, Factory> tasks() {
    return { { Tasks::name, [](ModelSourcePtr m, std::shared_ptr<Backend> b, const LoadOptions & o) -> std::unique_ptr<AnyPipeline> { return std::make_unique<PipelineOf<Tasks>>(std::move(m), std::move(b), o); } }... };
}

} // namespace

extern "C" {

// `options` is JSON: that of session_options(), and { "extension", "dtype", "subfolder", "graph_dtypes", "parts": { "<name>": <model> } }
EMSCRIPTEN_KEEPALIVE void * tfcpp_pipeline(ModelSourcePtr * model, const char * task, const char * options) {
    return guarded([&]() -> void * {
        static const auto known = tasks<FeatureExtraction, TokenClassification, QuestionAnswering, FillMask, ZeroShotClassification, TextClassification, TextGeneration, ImageTextToText, AudioTextToText, AnyToAny,
                                        Text2TextGeneration, Summarization, Translation, AutomaticSpeechRecognition, VoiceActivityDetection, AudioClassification, ZeroShotAudioClassification, Decision, TextToAudio,
                                        ImageClassification, ZeroShotImageClassification, ImageFeatureExtraction, ObjectDetection, ZeroShotObjectDetection, ImageSegmentation, BackgroundRemoval, DepthEstimation,
                                        ImageToImage, ImageToText, DocumentQuestionAnswering>();
        const auto it = known.find(task);
        if (it == known.end()) throw Error(std::string("unknown task '") + task + "'");
        const json  o = json::parse(options);
        LoadOptions load;
        load.session = session_options(o);
        set(o, "dtype", load.dtype);
        set(o, "subfolder", load.subfolder);
        set(o, "graph_dtypes", load.graph_dtypes);
        for (const auto & part : o.value("parts", json::object()).items()) load.parts[part.key()] = *reinterpret_cast<ModelSourcePtr *>(part.value().get<uintptr_t>());
        return it->second(*model, web::make_backend(o.at("extension")), load).release();
    });
}

// `inputs` is a JSON array, and so is the reply.
EMSCRIPTEN_KEEPALIVE char * tfcpp_pipeline_run(void * pipeline, const char * inputs, const char * options) {
    return guarded([&] { return strdup(static_cast<AnyPipeline *>(pipeline)->run(Ordered::parse(inputs), json::parse(options)).dump(-1, ' ', false, json::error_handler_t::replace).c_str()); });
}

EMSCRIPTEN_KEEPALIVE void tfcpp_pipeline_release(void * pipeline) {
    delete static_cast<AnyPipeline *>(pipeline);
}

} // extern "C"
