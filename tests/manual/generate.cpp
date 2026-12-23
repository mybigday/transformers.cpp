// Runs a text generation model and prints the text and the speed:
//   generate <repo dir | file.gtuf | file.litertlm> [--dtype q4] [--provider WebGPU [--provider-option key=value]] [--threads n] [--accuracy-level n] [--plain-graph]
//            [--config key=value] [--cache-length n] [--tokens n] [--sample] [--seed n]
//            [--save-cache file] [--load-cache file] [--raw] [--repeat n] [--batch n] [--schema <JSON schema> | --regex <pattern> | --grammar <EBNF>] <prompt> [next turn of the chat...]
// It runs on LiteRT when $TFCPP_LITERT_LIBRARY is set, and else on ONNX Runtime.
#include "ort_library.h"
#include "nlohmann/json.hpp"
#include "transformers/error.h"
#ifdef TEST_GRAMMAR
#include "transformers/grammar.h"
#endif
#ifdef TEST_LITERT
#include "transformers/litert.h"
#endif
#include "transformers/ort.h"
#include "transformers/pipeline.h"

#include <chrono>
#include <cstdio>

using namespace transformers;

int main(int argc, char ** argv) {
    try {
        std::string             path, save, saved;
        std::vector<std::string> prompts;
        LoadOptions             load;
        TextGeneration::Options options;
        bool                    raw = false, quiet = false;
        size_t                  repeat = 1, batch = 1;
        const auto split = [](const std::string & option) {
            const size_t equals = option.find('=');
            if (equals == std::string::npos) throw Error("an option must be key=value");
            return std::make_pair(option.substr(0, equals), option.substr(equals + 1));
        };
        for (int i = 1; i < argc; ++i) {
            const std::string a    = argv[i];
            const auto        next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
            if (a == "--dtype") load.dtype = next();
            else if (a == "--provider") load.session.providers.push_back({ next(), {} });
            else if (a == "--provider-option") {
                const auto [key, value] = split(next());
                if (load.session.providers.empty()) throw Error("--provider-option needs a --provider before it");
                load.session.providers.back().options[key] = value;
            }
            else if (a == "--threads") load.session.intra_op_threads = std::stoi(next());
            else if (a == "--cache-length") load.session.cache_length = std::stoul(next());
            else if (a == "--config") {
                const auto [key, value]  = split(next());
                load.session.config[key] = value;
            }
            else if (a == "--plain-graph") load.session.fuse_operators = false;
            else if (a == "--accuracy-level") load.session.accuracy_level = std::stoi(next());
            else if (a == "--tokens") options.max_new_tokens = options.min_new_tokens = std::stoul(next());
            else if (a == "--sample") options.do_sample = true;
            else if (a == "--greedy") options.do_sample = false;
            else if (a == "--seed") options.seed = std::stoul(next());
            else if (a == "--save-cache") save = next();
            else if (a == "--load-cache") saved = next();
            else if (a == "--raw") raw = true;
            else if (a == "--quiet") quiet = true;
            else if (a == "--repeat") repeat = std::stoul(next());
            else if (a == "--batch") batch = std::stoul(next());
#ifdef TEST_GRAMMAR
            else if (a == "--schema") options.logits_processors.push_back(json_schema(next()));
            else if (a == "--regex") options.logits_processors.push_back(regex(next()));
            else if (a == "--grammar") options.logits_processors.push_back(grammar(next()));
#endif
            else if (path.empty()) path = a;
            else prompts.push_back(a);
        }
        std::shared_ptr<Backend> backend;
#ifdef TEST_LITERT
        if (const char * litert = std::getenv("TFCPP_LITERT_LIBRARY")) backend = make_litert_backend(std::filesystem::u8path(litert));
#endif
        if (!backend) backend = make_ort_backend(ort_library());
        const auto   start = std::chrono::steady_clock::now();
        const auto   run   = pipeline<TextGeneration>(std::filesystem::u8path(path), backend, load);
        std::printf("loaded in %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        for (size_t r = 0; r < repeat; ++r) {
            nlohmann::json chat = nlohmann::json::array();
            if (batch == 1) options.cache = saved.empty() ? std::make_shared<DecoderCache>() : DecoderCache::load(std::filesystem::u8path(saved));
            for (const auto & prompt : prompts) {
                chat.push_back({ { "role", "user" }, { "content", prompt } });
                using Clock = std::chrono::steady_clock;
                Clock::time_point first;
                size_t            tokens = 0;
                options.on_token         = [&](const TextGeneration::Token & t) {
                    if (tokens++ == 0) first = Clock::now();
                    if (!quiet && t.input == 0) std::fputs(t.text.c_str(), stdout), std::fflush(stdout);
                    return true;
                };
                const Prompt input = raw ? Prompt(prompt) : Prompt::chat(chat.dump());
                const auto   start = Clock::now();
                const auto   out   = run->run_batch(std::vector<Prompt>(batch, input), options);
                const double prefill = std::chrono::duration<double>(first - start).count(), decode = std::chrono::duration<double>(Clock::now() - first).count();
                std::printf("%s%zu prompt tokens (%zu cached), first token after %.1f ms; %zu tokens, %.1f per second\n", quiet ? "" : "\n", out[0].prompt_tokens,
                            options.cache ? options.cache->reused() : 0, prefill * 1000, tokens, static_cast<double>(tokens - batch) / decode);
                chat.push_back({ { "role", "assistant" }, { "content", out[0].text } });
            }
            if (!save.empty()) {
                const auto before = std::chrono::steady_clock::now();
                options.cache->save(std::filesystem::u8path(save));
                std::printf("saved in %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count());
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
