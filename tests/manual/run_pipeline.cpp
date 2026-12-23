// Runs any task with inputs and options as JSON, for hf_parity.py:
//   run_pipeline <task> <model dir or .gtuf> <dtype> cases.json [<part> <model of LoadOptions::parts>]...
// where the cases are [{"input": ..., "options": {...}}, ...]. Writes the outputs as a JSON array.
#include "check.h"
#include "image_files.h"
#include "nlohmann/json.hpp"
#include "ort_library.h"
#ifdef TEST_LITERT
#include "transformers/litert.h"
#endif
#include "transformers/ort.h"
#include "transformers/pipeline.h"
#include "transformers/phonemizer.h"
#include "wav_files.h"

#include <chrono>
#include <cstring>
#include <fstream>

using namespace transformers;
using json = nlohmann::json;

namespace {

// ONNX Runtime, or LiteRT when TFCPP_BACKEND is "litert"
std::shared_ptr<Backend> backend() {
#ifdef TEST_LITERT
    const char * name = std::getenv("TFCPP_BACKEND");
    if (name && std::strcmp(name, "litert") == 0) {
        const char * path = std::getenv("TFCPP_LITERT_LIBRARY");
        return make_litert_backend(path ? std::filesystem::u8path(path) : std::filesystem::path());
    }
#endif
    return make_ort_backend(ort_library());
}

// Sets a field when the options have it.
template <class T> void set(const json & options, const char * key, T & field) {
    if (const auto it = options.find(key); it != options.end()) it->get_to(field);
}

// Images are written into files; the output has their names.
json to_json(const Image & image) {
    static int        count = 0;
    const std::string path  = (std::filesystem::temp_directory_path() / ("run_pipeline_" + std::to_string(count++) + ".raw")).u8string();
    std::ofstream(std::filesystem::u8path(path), std::ios::binary).write(reinterpret_cast<const char *>(image.pixels.data()), static_cast<std::streamsize>(image.pixels.size()));
    return { { "file", path }, { "shape", { image.height, image.width, image.channels } } };
}

json to_json(const Tensor & tensor) {
    return { { "values", std::vector<float>(tensor.as<float>(), tensor.as<float>() + tensor.count()) }, { "shape", tensor.shape() } };
}

json to_json(const Audio & audio) { return { { "samples", audio.samples }, { "sampling_rate", audio.sampling_rate } }; }

json to_json(const std::vector<Detection> & found) {
    json out = json::array();
    for (const auto & d : found) out.push_back({ { "label", d.label }, { "score", d.score }, { "box", { d.box.xmin, d.box.ymin, d.box.xmax, d.box.ymax } } });
    return out;
}

json to_json(const std::vector<Label> & labels) {
    json out = json::array();
    for (const auto & l : labels) out.push_back({ { "label", l.label }, { "score", l.score } });
    return out;
}

template <class Task, class Input, class Options, class Output>
json run(const std::string & model, const LoadOptions & load, const json & cases, Input && input, Options && options, Output && output) {
    const auto p   = pipeline<Task>(std::filesystem::u8path(model), backend(), load);
    json       out = json::array();
    for (const auto & c : cases) {
        const auto             in = input(c.at("input"));
        typename Task::Options o;
        options(c.value("options", json::object()), o);
        const auto begin  = std::chrono::steady_clock::now();
        const auto result = p->run(in, o);
        std::fprintf(stderr, "%.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        out.push_back(output(result));
    }
    return out;
}

const auto kImage  = [](const json & j) { return read_pnm(j); };
const auto kAudio  = [](const json & j) { return read_wav(j); };
const auto kOutput = [](const auto & result) { return to_json(result); };
const auto kText   = [](const json & j) { return j.get<std::string>(); };

ImageTextToText::Input multimodal(const json & j) {
    ImageTextToText::Input out{ j.count("messages") ? Prompt::chat(j["messages"].dump()) : Prompt(j.at("text").get<std::string>()), {}, {} };
    for (const auto & image : j.value("images", json::array())) out.images.push_back(read_pnm(image));
    for (const auto & audio : j.value("audios", json::array())) out.audios.push_back(read_wav(audio));
    return out;
}

template <class Task> json text2text(const std::string & model, const LoadOptions & load, const json & cases) {
    return run<Task>(model, load, cases, kText, [](const json & j, typename Task::Options & o) {
        static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
        if constexpr (std::is_same_v<Task, Translation>) {
            set(j, "src_lang", o.source_language);
            set(j, "tgt_lang", o.target_language);
        }
    }, [](const typename Task::Output & r) { return json{ { "text", r.text } }; });
}

json run_task(const std::string & task, const std::string & model, const LoadOptions & load, const json & cases) {
    if (task == TokenClassification::name) {
        using T = TokenClassification;
        return run<T>(model, load, cases, kText, [](const json & j, T::Options & o) {
            static const std::map<std::string, T::Aggregation> names{ { "none", T::Aggregation::none }, { "simple", T::Aggregation::simple }, { "first", T::Aggregation::first }, { "average", T::Aggregation::average }, { "max", T::Aggregation::max } };
            o.aggregation = names.at(j.value("aggregation_strategy", "none"));
            set(j, "ignore_labels", o.ignore_labels);
            set(j, "stride", o.stride);
        }, [](const T::Output & r) {
            json out = json::array();
            for (const auto & e : r) out.push_back({ { "label", e.label }, { "score", e.score }, { "word", e.word }, { "start", e.start }, { "end", e.end } });
            return out;
        });
    }
    if (task == QuestionAnswering::name) {
        using T = QuestionAnswering;
        return run<T>(model, load, cases, [](const json & j) { return T::Input{ j.at("question"), j.at("context") }; }, [](const json & j, T::Options & o) {
            set(j, "top_k", o.top_k);
            set(j, "max_answer_len", o.max_answer_length);
            set(j, "handle_impossible_answer", o.impossible_answer);
            set(j, "align_to_words", o.align_to_words);
        }, [](const T::Output & r) {
            json out = json::array();
            for (const auto & a : r) out.push_back({ { "answer", a.text }, { "score", a.score }, { "start", a.start }, { "end", a.end } });
            return out;
        });
    }
    if (task == FillMask::name) {
        using T = FillMask;
        return run<T>(model, load, cases, kText, [](const json & j, T::Options & o) {
            set(j, "top_k", o.top_k);
            set(j, "targets", o.targets);
        }, [](const T::Output & r) {
            json out = json::array();
            for (const auto & mask : r) {
                json row = json::array();
                for (const auto & c : mask) row.push_back({ { "token", c.id }, { "token_str", c.token }, { "score", c.score }, { "sequence", c.text } });
                out.push_back(row);
            }
            return out;
        });
    }
    if (task == ZeroShotClassification::name) {
        using T = ZeroShotClassification;
        return run<T>(model, load, cases, kText, [](const json & j, T::Options & o) {
            set(j, "candidate_labels", o.labels);
            set(j, "hypothesis_template", o.hypothesis_template);
            set(j, "multi_label", o.multi_label);
        }, kOutput);
    }
    if (task == Summarization::name) return text2text<Summarization>(model, load, cases);
    if (task == Translation::name) return text2text<Translation>(model, load, cases);
    if (task == Text2TextGeneration::name) return text2text<Text2TextGeneration>(model, load, cases);
    if (task == AudioClassification::name) {
        return run<AudioClassification>(model, load, cases, kAudio, [](const json & j, auto & o) {
            set(j, "top_k", o.top_k);
            set(j, "multi_label", o.multi_label);
        }, kOutput);
    }
    if (task == ZeroShotAudioClassification::name) {
        return run<ZeroShotAudioClassification>(model, load, cases, kAudio, [](const json & j, auto & o) {
            set(j, "candidate_labels", o.labels);
            set(j, "hypothesis_template", o.hypothesis_template);
        }, kOutput);
    }
    if (task == TextToAudio::name) {
        return run<TextToAudio>(model, load, cases, kText, [](const json & j, TextToAudio::Options & o) {
            static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
            if (j.count("seed")) o.seed = j["seed"].get<uint64_t>();
            if (j.count("speed")) o.speed = j["speed"].get<double>();
            if (j.count("guidance_scale")) o.guidance_scale = j["guidance_scale"].get<double>();
            set(j, "num_inference_steps", o.num_inference_steps);
            set(j, "exaggeration", o.exaggeration);
            if (const auto all = j.value("phonemes", std::map<std::string, std::string>{}); !all.empty()) o.phonemize = [all](const std::string & text) { return all.at(text); };
            if (j.count("pinyin")) o.phonemize = pinyin(std::filesystem::u8path(j["pinyin"].get<std::string>()));
            if (j.count("phonemis")) { // the language, the directory, and whether to write IPA
                PhonemisOptions how;
                how.ipa     = j["phonemis"].at(2).get<bool>();
                auto words  = phonemis(j["phonemis"].at(0), std::filesystem::u8path(j["phonemis"].at(1).get<std::string>()), how);
                o.phonemize = j.count("pinyin") ? chinese_and_words(o.phonemize, std::move(words)) : std::move(words);
            }
            if (j.count("speaker_audio")) o.speaker_audio = read_wav(j["speaker_audio"]);
            if (j.count("speaker")) o.speaker = json::parse(open_file(std::filesystem::u8path(j["speaker"].get<std::string>()))->text());
            if (j.count("speaker_embeddings")) { // a file
                const std::string bytes = open_file(std::filesystem::u8path(j["speaker_embeddings"].get<std::string>()))->text();
                o.speaker_embeddings.resize(bytes.size() / sizeof(float));
                std::memcpy(o.speaker_embeddings.data(), bytes.data(), o.speaker_embeddings.size() * sizeof(float));
            }
        }, kOutput);
    }
    if (task == VoiceActivityDetection::name) {
        using T = VoiceActivityDetection;
        return run<T>(model, load, cases, [](const json & j) { return read_wav(j); }, [](const json & j, T::Options & o) { set(j, "threshold", o.threshold); }, [](const T::Output & r) {
            json segments = json::array();
            for (const auto & s : r.segments) segments.push_back({ s.start, s.end });
            return json{ { "segments", segments }, { "probabilities", r.probabilities }, { "frame_length", r.frame_length } };
        });
    }
    if (task == Decision::name) {
        json out = json::array();
        const auto p = pipeline<Decision>(std::filesystem::u8path(model), backend(), load);
        for (const auto & c : cases) { // the order of the keys matters, so the request is a text
            const auto input = Decision::Input::from_json(c.at("input").get<std::string>());
            out.push_back(json::parse(p->run(input).to_json(input)));
        }
        return out;
    }
    if (task == ImageClassification::name) return run<ImageClassification>(model, load, cases, kImage, [](const json & j, auto & o) { set(j, "top_k", o.top_k); }, kOutput);
    if (task == ZeroShotImageClassification::name) {
        return run<ZeroShotImageClassification>(model, load, cases, kImage, [](const json & j, auto & o) {
            set(j, "candidate_labels", o.labels);
            set(j, "hypothesis_template", o.hypothesis_template);
        }, kOutput);
    }
    if (task == ImageFeatureExtraction::name) return run<ImageFeatureExtraction>(model, load, cases, kImage, [](const json & j, auto & o) { set(j, "pool", o.pool); }, kOutput);
    if (task == ObjectDetection::name) return run<ObjectDetection>(model, load, cases, kImage, [](const json & j, auto & o) { set(j, "threshold", o.threshold); }, kOutput);
    if (task == ZeroShotObjectDetection::name) {
        return run<ZeroShotObjectDetection>(model, load, cases, kImage, [](const json & j, auto & o) {
            set(j, "candidate_labels", o.labels);
            set(j, "threshold", o.threshold);
            set(j, "top_k", o.top_k);
        }, kOutput);
    }
    if (task == ImageSegmentation::name) {
        using T = ImageSegmentation;
        return run<T>(model, load, cases, kImage, [](const json & j, T::Options & o) {
            static const std::map<std::string, T::Subtask> names{ { "", T::Subtask::automatic }, { "semantic", T::Subtask::semantic }, { "panoptic", T::Subtask::panoptic } };
            o.subtask = names.at(j.value("subtask", ""));
            set(j, "threshold", o.threshold);
            set(j, "labels_to_fuse", o.labels_to_fuse);
        }, [](const T::Output & r) {
            json out = json::array();
            for (const auto & s : r) out.push_back({ { "label", s.label }, { "score", s.score ? json(*s.score) : json() }, { "mask", to_json(s.mask) } });
            return out;
        });
    }
    const auto none = [](const json &, auto &) {};
    if (task == BackgroundRemoval::name) return run<BackgroundRemoval>(model, load, cases, kImage, none, kOutput);
    if (task == ImageToImage::name) return run<ImageToImage>(model, load, cases, kImage, none, kOutput);
    if (task == DepthEstimation::name) {
        return run<DepthEstimation>(model, load, cases, kImage, none, [](const auto & r) { return json{ { "predicted_depth", to_json(r.depth) }, { "depth", to_json(r.image) } }; });
    }
    if (task == ImageToText::name) {
        return run<ImageToText>(model, load, cases, kImage, [](const json & j, auto & o) { static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j); }, [](const auto & r) { return json{ { "text", r.text } }; });
    }
    if (task == DocumentQuestionAnswering::name) {
        using T = DocumentQuestionAnswering;
        return run<T>(model, load, cases, [](const json & j) { return T::Input{ read_pnm(j.at("image")), j.at("question") }; }, [](const json & j, auto & o) { o = GenerationOptions::from_json(j); }, [](const auto & r) { return json{ { "answer", r.answer } }; });
    }
    if (task == ImageTextToText::name || task == AudioTextToText::name || task == AnyToAny::name) {
        // {"text": ... or "messages": [...], "images": [files], "audios": [files]}; with "turns" in the options, each case goes on with the cache of the last one
        const auto cache = std::make_shared<DecoderCache>();
        const auto go    = [&](auto one) {
            using T = decltype(one);
            return run<T>(model, load, cases, [](const json & j) { return multimodal(j); }, [&](const json & j, typename T::Options & o) {
                static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(j);
                set(j, "stop_strings", o.stop_strings);
                if (j.value("turns", false)) o.cache = cache;
            }, [&](const typename T::Output & r) {
                json regions = json::array();
                for (const auto & region : r.regions) regions.push_back({ { "label", region.label }, { "corners", region.corners } });
                return json{ { "text", r.text }, { "ids", r.ids }, { "prompt_tokens", r.prompt_tokens }, { "regions", regions }, { "reused", cache->reused() } };
            });
        };
        return task == ImageTextToText::name ? go(ImageTextToText()) : task == AnyToAny::name ? go(AnyToAny()) : go(AudioTextToText());
    }
    if (task == "processor") { // not a task: writes all values into files, for inputs as above
        const auto source    = open_model(std::filesystem::u8path(model));
        const auto processor = load_processor(*source);
        json       out       = json::array();
        for (const auto & c : cases) {
            const auto     in = multimodal(c.at("input"));
            ProcessorInput input;
            ChatOptions    chat = in.prompt.chat_options.value_or(ChatOptions());
            chat.add_generation_prompt = true;
            input.texts              = { in.prompt.chat_options ? processor->tokenizer().apply_chat_template(in.prompt.text, chat) : in.prompt.text };
            input.images             = in.images;
            input.audios             = in.audios;
            input.add_special_tokens = !in.prompt.chat_options;
            json one{ { "prompt", input.texts[0].text } };
            for (const auto & value : (*processor)(input)) {
                const Tensor      t    = value.second->to_cpu();
                const std::string file = c.at("options").at("out").get<std::string>() + "." + value.first;
                std::ofstream(std::filesystem::u8path(file), std::ios::binary).write(static_cast<const char *>(t.data()), static_cast<std::streamsize>(t.bytes()));
                one["values"][value.first] = { { "file", file }, { "shape", t.shape() }, { "dtype", t.dtype() == DType::f32 ? "float32" : t.dtype() == DType::i64 ? "int64" : "bool" } };
            }
            out.push_back(one);
        }
        return out;
    }
    if (task == "image-processor" || task == "feature-extractor") { // not a task: writes the values into files
        const auto processor = load_processor(*open_model(std::filesystem::u8path(model)));
        json       out       = json::array();
        for (const auto & c : cases) {
            const bool   image  = task == "image-processor";
            const auto   values = image ? processor->image_processor()({ read_pnm(c.at("input")) }) : processor->feature_extractor()(read_wav(c.at("input")));
            const Tensor pixels = values.at(image ? "pixel_values" : values.count("input_features") ? "input_features" : "input_values")->to_cpu();
            std::ofstream(std::filesystem::u8path(c.at("options").at("out").get<std::string>()), std::ios::binary).write(reinterpret_cast<const char *>(pixels.data()), static_cast<std::streamsize>(pixels.bytes()));
            out.push_back(pixels.shape());
        }
        return out;
    }
    throw std::runtime_error("unknown task " + task);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 5) return std::fprintf(stderr, "usage: run_pipeline <task> <model> <dtype> cases.json [<part> <model>]...\n"), 2;
    try {
        LoadOptions load;
        load.dtype = argv[3];
        for (int i = 5; i + 1 < argc; i += 2) load.parts[argv[i]] = open_model(std::filesystem::u8path(argv[i + 1]));
        const auto cases = json::parse(open_file(std::filesystem::u8path(argv[4]))->text());
        std::printf("%s\n", run_task(argv[1], argv[2], load, cases).dump().c_str());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
