#include "serve_command.h"

#include "server.h"
#include "transformers/error.h"
#ifdef TFCPP_SERVE_LITERT
#include "transformers/litert.h"
#endif
#include "transformers/model.h"
#ifdef TFCPP_SERVE_ORT
#include "transformers/ort.h"
#endif
#include "transformers/phonemizer.h"
#include "transformers/registry.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <thread>

namespace fs = std::filesystem;

namespace transformers::serve {

const char kServeUsage[] =
    "  tfcpp serve [name=]<repo dir | file.gtuf | file.litertlm>... [options]\n"
    "      answers HTTP requests in the format of OpenAI at http://localhost:8000/v1\n"
    "      --host <address>  --port <number>\n"
    "      --api-key <key>           clients must send it; or set TFCPP_API_KEY\n"
    "      --cors <origin | *>       web pages from there may use the server\n"
    "      --max-tokens <n>          of an answer, when the request does not say it (2048)\n"
    "      --cached-chats <n>        how many chats go on without reading them again (2)\n"
    "      --cache-dir <dir>         keeps what was computed for these chats there when the server ends\n"
    "      --pooling mean|cls|last   of embeddings\n"
    "      --backend ort|litert      not set: by the files of the model\n"
    "      --ort-library <path>  --litert-library <path>\n"
    "      --dtype <type>  --subfolder <dir>  --provider <name>  --provider-option <key=value>  --threads <n>  --cache-length <n>\n"
    "      of the model that is named before them:\n"
    "      --part <name=path>        another model that it needs, such as codec=WavTokenizer for OuteTTS\n"
    "      --voices <dir>            more voices: .bin, .speaker, .safetensors, .wav or .json files\n"
    "      --phonemis <language=dir> makes phonemes of text, with the data of Phonemis for a language, such as en-us\n"
    "      --pinyin <dir>            makes pinyin of Chinese, with the dictionary of cpp-pinyin\n"
    "      --quiet                   no line for each request\n";

namespace {

std::atomic<bool> interrupted{ false };

void on_signal(int) { interrupted = true; }

size_t number(const std::string & text, const std::string & option) {
    if (text.empty() || text.size() > 9 || text.find_first_not_of("0123456789") != std::string::npos) throw Error(option + " must be a number");
    return std::stoul(text);
}

std::shared_ptr<Backend> make_backend(const std::string & name, const std::string & library) {
#ifdef TFCPP_SERVE_ORT
    if (name == "ort") return library.empty() ? make_ort_backend() : make_ort_backend(fs::u8path(library));
#endif
#ifdef TFCPP_SERVE_LITERT
    if (name == "litert") return library.empty() ? make_litert_backend() : make_litert_backend(fs::u8path(library));
#endif
    (void) library;
    throw Error("this build has no backend '" + name + "'");
}

// LiteRT for models that have only its files
std::string backend_for(const ModelSource & source) {
    bool tflite = false;
    for (const auto & file : source.list()) {
        const auto ends = [&](const std::string & end) { return file.name.size() >= end.size() && file.name.compare(file.name.size() - end.size(), end.size(), end) == 0; };
        if (ends(".onnx")) return "ort";
        tflite |= ends(".tflite");
    }
    return tflite ? "litert" : "ort";
}

struct Given {
    std::string                                      path;
    std::string                                      voices, pinyin;
    std::vector<std::pair<std::string, std::string>> phonemis; // language, directory
    std::vector<std::pair<std::string, std::string>> parts;    // name, path
};

} // namespace

int serve_command(const std::vector<std::string> & args) {
    ServerSettings                     server;
    ModelSettings                      model;
    std::string                        backend;
    std::map<std::string, std::string> libraries;
    std::vector<Given>                 given;
    if (const char * key = std::getenv("TFCPP_API_KEY")) server.api_key = key;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a = args[i];
        if (a.compare(0, 2, "--") != 0) {
            given.push_back({ a, {}, {}, {}, {} });
            continue;
        }
        if (a == "--quiet") {
            server.log = false;
            continue;
        }
        if (++i == args.size()) return -1;
        const std::string & value = args[i];
        if (a == "--voices" || a == "--pinyin" || a == "--phonemis" || a == "--part") {
            if (given.empty()) throw Error(a + " must be after the model that it is for");
            const size_t equals = value.find('=');
            if (a == "--voices") given.back().voices = value;
            else if (a == "--pinyin") given.back().pinyin = value;
            else if (equals == std::string::npos) throw Error(a + " must be name=path");
            else (a == "--part" ? given.back().parts : given.back().phonemis).emplace_back(value.substr(0, equals), value.substr(equals + 1));
        }
        else if (a == "--host") server.host = value;
        else if (a == "--port") server.port = static_cast<int>(number(value, a));
        else if (a == "--api-key") server.api_key = value;
        else if (a == "--cors") server.cors_origin = value;
        else if (a == "--max-tokens") server.max_tokens = std::max<size_t>(1, number(value, a));
        else if (a == "--cached-chats") model.cached_chats = number(value, a);
        else if (a == "--cache-dir") model.cache_dir = fs::u8path(value);
        else if (a == "--pooling") {
            using Pooling = FeatureExtraction::Pooling;
            const std::map<std::string, Pooling> names{ { "mean", Pooling::mean }, { "cls", Pooling::cls }, { "last", Pooling::last_token } };
            if (!names.count(value)) return -1;
            model.pooling = names.at(value);
        }
        else if (a == "--backend") backend = value;
        else if (a == "--ort-library") libraries["ort"] = value;
        else if (a == "--litert-library") libraries["litert"] = value;
        else if (a == "--dtype") model.load.dtype = value;
        else if (a == "--subfolder") model.load.subfolder = value;
        else if (a == "--provider") model.load.session.providers.push_back({ value, {} });
        else if (a == "--provider-option") {
            const size_t equals = value.find('=');
            if (equals == std::string::npos || model.load.session.providers.empty()) throw Error("--provider-option must be key=value, after a --provider");
            model.load.session.providers.back().options[value.substr(0, equals)] = value.substr(equals + 1);
        }
        else if (a == "--threads") model.load.session.intra_op_threads = static_cast<int>(number(value, a));
        else if (a == "--cache-length") model.load.session.cache_length = number(value, a);
        else return -1;
    }
    if (given.empty() || server.port > 65535) return -1;
    if (!model.cache_dir.empty() && !model.cached_chats) throw Error("--cache-dir needs --cached-chats over 0");
    if (server.api_key.find_first_of("\r\n") != std::string::npos) throw Error("the API key has a line break");

    const auto                                      registry = std::make_shared<const Registry>(Registry::builtin());
    std::map<std::string, std::shared_ptr<Backend>> backends;
    std::vector<std::unique_ptr<ServedModel>>       models;
    for (const auto & one : given) {
        // "=" can also be in a path.
        const size_t      equals = one.path.find('=');
        const bool        named  = equals != std::string::npos && equals && !fs::exists(fs::u8path(one.path));
        const fs::path    path   = fs::u8path(named ? one.path.substr(equals + 1) : one.path);
        const auto        source = open_model(path);
        const fs::path    whole  = fs::absolute(path).lexically_normal();
        const fs::path    last   = whole.has_filename() ? whole.filename() : whole.parent_path().filename();
        const std::string name   = named ? one.path.substr(0, equals) : (fs::is_directory(path) ? last : last.stem()).u8string();
        if (std::any_of(models.begin(), models.end(), [&](const auto & m) { return m->name() == name; })) throw Error("two models have the name '" + name + "': give one as name=path");
        const std::string kind = backend.empty() ? backend_for(*source) : backend;
        if (!backends[kind]) backends[kind] = make_backend(kind, libraries[kind]);

        ModelSettings settings = model;
        if (!one.voices.empty()) settings.voices = open_directory(fs::u8path(one.voices));
        for (const auto & [part, where] : one.parts) settings.load.parts[part] = open_model(fs::u8path(where));
        for (const auto & [language, dir] : one.phonemis) {
            PhonemisOptions how;
            how.ipa = make_context(source, backends[kind], settings.load, registry)->config().value("model_type", "") != "style_text_to_speech_2"; // Kokoro has letters of its own
            settings.phonemizers.emplace_back(language, phonemis(language, fs::u8path(dir), how));
        }
        if (!one.pinyin.empty()) {
            auto chinese = pinyin(fs::u8path(one.pinyin));
            if (!settings.phonemizers.empty()) chinese = chinese_and_words(std::move(chinese), settings.phonemizers[0].second);
            settings.phonemizers.insert(settings.phonemizers.begin(), { "zh", std::move(chinese) });
        }
        models.push_back(std::make_unique<ServedModel>(name, source, backends[kind], std::move(settings), registry));
        const auto        start = std::chrono::steady_clock::now();
        std::string       task;
        try {
            task = models.back()->load();
        } catch (const std::exception & e) {
            throw Error(name + ": " + e.what());
        }
        std::fprintf(stderr, "%s: %s with %s, loaded in %.1f s\n", name.c_str(), task.c_str(), backends[kind]->name().c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }

    const std::string host = server.host;
    if (server.api_key.empty() && host != "localhost" && host != "127.0.0.1" && host != "::1") std::fprintf(stderr, "warning: anyone who can reach %s can use this server; --api-key sets a key\n", host.c_str());
    Server    running(std::move(models), std::move(server));
    const int port = running.bind();
    std::fprintf(stderr, "listening on http://%s:%d/v1\n", host.find(':') == std::string::npos ? host.c_str() : ("[" + host + "]").c_str(), port);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::atomic<bool> ended{ false };
    std::thread       watch([&] { // a signal handler itself may do almost nothing
        while (!interrupted && !ended) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (interrupted) running.stop();
    });
    running.run();
    ended = true;
    watch.join();
    return 0;
}

} // namespace transformers::serve
