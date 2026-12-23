// Loads and runs one graph of a real model, and prints a hash of the outputs and what it cost.
#include "ort_library.h"
#include "transformers/error.h"
#include "transformers/ort.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>

using namespace transformers;

namespace {

long status_mb(const char * key) { // Linux only; -1 elsewhere
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
        if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key) + 1) / 1024;
    }
    return -1;
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Plausible values by input name: enough to run text encoders, decoders with a cache, and Whisper.
Tensor make_input(const ValueInfo & info) {
    const auto has   = [&](const char * part) { return info.name.find(part) != std::string::npos; };
    Shape      shape = info.shape;
    if (has("past_key_values")) { // [batch, heads, length, size]: an empty cache
        shape[0] = 1;
        shape[2] = 0;
    } else if (has("encoder_hidden_states")) {
        shape = { 1, 1500, shape[2] };
    } else if (has("input_features")) {
        shape = { 1, 80, 3000 };
    } else if (shape.size() == 2) {
        shape = { 1, 8 };
    }
    Tensor t(info.dtype, shape);
    if (info.dtype == DType::i64) {
        for (size_t i = 0; i < t.count(); ++i) {
            t.as<int64_t>()[i] = has("mask") ? 1 : has("position") ? static_cast<int64_t>(i) : has("type") ? 0 : 100 + 37 * i;
        }
    } else if (info.dtype == DType::f32) {
        for (size_t i = 0; i < t.count(); ++i) t.as<float>()[i] = static_cast<float>(i % 200) / 100 - 1;
    }
    return t;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: real_model <repo dir | file.gtuf> <graph.onnx> [copy]\n");
        return 2;
    }
    try {
        const auto backend = make_ort_backend(ort_library());
        const auto source  = open_model(std::filesystem::u8path(argv[1]));
        // "copy" is the usual way: the runtime parses the whole model from memory.
        const bool copy = argc > 3 && std::string(argv[3]) == "copy";
        struct InMemory final : ModelSource {
            BlobPtr                blob;
            std::vector<FileEntry> list() const override { return {}; }
            BlobPtr                find(const std::string &) const override { return blob; }
        } in_memory;

        SessionOptions options;
        options.intra_op_threads = 4;
        const long before        = status_mb("RssAnon");
        const auto start         = std::chrono::steady_clock::now();
        std::unique_ptr<Session> session;
        if (copy) {
            auto text      = std::make_shared<std::string>(source->get(argv[2])->text());
            in_memory.blob = memory_blob(text->data(), text->size(), text);
            text.reset();
            session = backend->load(in_memory, argv[2], options);
            in_memory.blob.reset();
        } else {
            session = backend->load(*source, argv[2], options);
        }
        const double load = ms_since(start);
        const long   anon = status_mb("RssAnon") - before;

        ValueMap feeds;
        for (const auto & input : session->inputs()) feeds[input.name] = make_value(make_input(input));
        uint64_t hash = 1469598103934665603ull;
        for (const auto & [name, value] : session->run(feeds)) {
            const Tensor t = value->to_cpu();
            for (size_t i = 0; i < t.bytes(); ++i) hash = (hash ^ t.as<uint8_t>()[i]) * 1099511628211ull;
        }
        const auto run_start = std::chrono::steady_clock::now();
        session->run(feeds);
        std::printf("%-6s load=%6.0f ms  anon=+%4ld MB  peak=%5ld MB  run=%7.1f ms  outputs=%zu  hash=%016llx\n", copy ? "copy" : "mapped",
                    load, anon, status_mb("VmHWM"), ms_since(run_start), session->outputs().size(), static_cast<unsigned long long>(hash));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
