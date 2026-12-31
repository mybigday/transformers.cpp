// The pipelines for transformers.mjs: ../common, where the ids are those of JavaScript objects.
#include "../common/pipelines.h"
#include "exports.h"

using namespace transformers;
using json = nlohmann::json;
using bindings::AnyPipeline;
using bindings::HeldCache;
using bindings::Ordered;

// clang-format off
EM_JS(int, tfcpp_js_text, (int callback, int input, const char * text), { return Module.tfcpp.get(callback)(UTF8ToString(text), input) !== false; });
// clang-format on

namespace {

class JsObjects final : public bindings::Objects {
public:
    BlobPtr read(const Ordered & data) override { return web::make_blob(data.at("$data"), data.at("size").get<uint64_t>()); }
    json    write(DType dtype, const void * data, size_t count) override {
        Tensor t(dtype, { static_cast<int64_t>(count) }, const_cast<void *>(data), nullptr);
        return { { "$data", web::release_id(*make_value(t)) } };
    }
    json write(const Tensor & tensor) override { return { { "$tensor", web::release_id(*make_value(tensor)) } }; }
    bool on_text(int callback, size_t input, const std::string & text) override { return tfcpp_js_text(callback, static_cast<int>(input), text.c_str()) != 0; }
};

char * copy(const std::string & text) { return strdup(text.c_str()); }

} // namespace

extern "C" {

// `options` is JSON: that of make_pipeline(), and { "extension", "parts": { "<name>": <model> } }
EMSCRIPTEN_KEEPALIVE void * tfcpp_pipeline(ModelSourcePtr * model, const char * task, const char * options) {
    return guarded([&]() -> void * {
        const json                            o = json::parse(options);
        std::map<std::string, ModelSourcePtr> parts;
        const json                            pointers = o.value("parts", json::object());
        for (const auto & part : pointers.items()) parts[part.key()] = *reinterpret_cast<ModelSourcePtr *>(part.value().get<uintptr_t>());
        return bindings::make_pipeline(task, *model, web::make_backend(o.at("extension")), o, std::move(parts)).release();
    });
}

// `inputs` is a JSON array, and so is the reply. `cache` can be null.
EMSCRIPTEN_KEEPALIVE char * tfcpp_pipeline_run(void * pipeline, const char * inputs, const char * options, HeldCache * cache) {
    return guarded([&] {
        JsObjects objects;
        return copy(static_cast<AnyPipeline *>(pipeline)->run(Ordered::parse(inputs), json::parse(options), objects, cache).dump(-1, ' ', false, json::error_handler_t::replace));
    });
}

EMSCRIPTEN_KEEPALIVE void tfcpp_pipeline_release(void * pipeline) {
    delete static_cast<AnyPipeline *>(pipeline);
}

// ---- caches

EMSCRIPTEN_KEEPALIVE HeldCache * tfcpp_cache_new(const char * options) {
    return guarded([&] { return new HeldCache(json::parse(options)); });
}

// The file stays with JavaScript until the first use.
EMSCRIPTEN_KEEPALIVE HeldCache * tfcpp_cache_load(const char * options, int id, double size) {
    return guarded([&] {
        auto file = web::make_blob(id, uint64_t(size));
        return new HeldCache(json::parse(options), std::move(file));
    });
}

EMSCRIPTEN_KEEPALIVE char * tfcpp_cache_save(HeldCache * cache) {
    return guarded([&] {
        const std::string bytes = cache->bytes();
        return copy(JsObjects().write(DType::u8, bytes.data(), bytes.size()).dump());
    });
}

EMSCRIPTEN_KEEPALIVE char * tfcpp_cache_info(HeldCache * cache) {
    return guarded([&] { return copy(cache->info().dump()); });
}

EMSCRIPTEN_KEEPALIVE int tfcpp_cache_clear(HeldCache * cache) {
    return guarded([&] { return cache->clear(), 1; });
}

EMSCRIPTEN_KEEPALIVE void tfcpp_cache_release(HeldCache * cache) {
    delete cache;
}

// The text that the model gets for a chat
EMSCRIPTEN_KEEPALIVE char * tfcpp_chat_text(ModelSourcePtr * model, const char * chat) {
    return guarded([&] { return copy(bindings::chat_text(**model, Ordered::parse(chat))); });
}

// ---- an audio that is still coming

using Stream = VoiceActivityDetection::Stream;

EMSCRIPTEN_KEEPALIVE Stream * tfcpp_stream(void * pipeline, int sampling_rate, const char * options) {
    return guarded([&] { return static_cast<AnyPipeline *>(pipeline)->stream(sampling_rate, json::parse(options)).release(); });
}

// `samples` is JSON as in inputs; null ends the audio. The reply has the events, and what the stream says of itself.
EMSCRIPTEN_KEEPALIVE char * tfcpp_stream_push(Stream * stream, const char * samples) {
    return guarded([&] {
        JsObjects     objects;
        const Ordered data = Ordered::parse(samples);
        return copy(bindings::push_json(*stream, data.is_null() ? nullptr : objects.read(data), objects).dump());
    });
}

EMSCRIPTEN_KEEPALIVE int tfcpp_stream_set(Stream * stream, const char * options) {
    return guarded([&] {
        if (*options) stream->set_options(bindings::vad_options(json::parse(options)));
        else stream->reset();
        return 1;
    });
}

EMSCRIPTEN_KEEPALIVE void tfcpp_stream_release(Stream * stream) {
    delete stream;
}

} // extern "C"
