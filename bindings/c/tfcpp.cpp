#include "tfcpp.h"

#include "../common/pipelines.h"
#include "transformers/error.h"
#include "transformers/stop.h"
#ifdef TFCPP_BACKEND_LITERT
#    include "transformers/litert.h"
#endif
#ifdef TFCPP_BACKEND_ORT
#    include "transformers/ort.h"
#endif

#include "media.h"

#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

using namespace transformers;
using json = nlohmann::json;
using bindings::Ordered;

struct tfcpp_runtime {
    std::shared_ptr<Backend> backend;
    std::string              version;
};
struct tfcpp_model {
    ModelSourcePtr source;
};
struct tfcpp_pipeline {
    std::unique_ptr<bindings::AnyPipeline> pipeline;
};
struct tfcpp_stream {
    std::unique_ptr<VoiceActivityDetection::Stream> stream;
};
struct tfcpp_stop {
    StopSource source;
};
struct tfcpp_cache {
    bindings::HeldCache cache;
};
struct tfcpp_result {
    std::string                       text;
    std::vector<std::vector<uint8_t>> data;
};

namespace {

thread_local std::string g_error;

template <typename F> auto guarded(F && f) -> decltype(f()) {
    try {
        g_error.clear();
        return f();
    } catch (const std::exception & e) {
        g_error = e.what();
    } catch (...) {
        g_error = "unknown error";
    }
    return {};
}

json parse(const char * text) { return text && *text ? json::parse(text) : json::object(); }

std::string dump(const Ordered & j) { return j.dump(-1, ' ', false, Ordered::error_handler_t::replace); }
std::string dump(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

class Bytes final : public bindings::Objects {
public:
    Bytes(tfcpp_result & result, const tfcpp_bytes * data, size_t count, tfcpp_on_text on_text, void * user) : result_(result), data_(data), count_(count), on_text_(on_text), user_(user) {}

    BlobPtr read(const Ordered & data) override {
        const auto index = data.at("$data").get<size_t>();
        if (index >= count_) throw Error("there is no data " + std::to_string(index));
        if (data.at("size").get<size_t>() != data_[index].size) throw Error("data " + std::to_string(index) + " has another size");
        return memory_blob(data_[index].data, data_[index].size);
    }
    json write(DType dtype, const void * data, size_t count) override {
        const auto * from = static_cast<const uint8_t *>(data);
        result_.data.emplace_back(from, from + count * dtype_size(dtype));
        return { { "$data", result_.data.size() - 1 }, { "type", dtype_name(dtype) } };
    }
    json write(const Tensor & tensor) override {
        const auto * from = static_cast<const uint8_t *>(tensor.data());
        result_.data.emplace_back(from, from + tensor.bytes());
        return { { "$tensor", result_.data.size() - 1 }, { "type", dtype_name(tensor.dtype()) }, { "dims", tensor.shape() } };
    }
    bool on_text(int, size_t input, const std::string & text) override { return !on_text_ || on_text_(user_, input, text.c_str()) != 0; }

    Image image_file(const Ordered & file) override { return serve::decode_image(contents(file)); }
    Audio audio_file(const Ordered & file, int sampling_rate) override { return serve::decode_audio(contents(file), sampling_rate); }
    Audio decode_audio(std::string_view file, int sampling_rate) override { return serve::decode_audio(file, sampling_rate); }
    BlobPtr file(const Ordered & file) override { return open_file(std::filesystem::u8path(file.at("$file").get<std::string>())); }

private:
    std::string contents(const Ordered & from) { return file(from)->text(); }

    tfcpp_result &      result_;
    const tfcpp_bytes * data_;
    size_t              count_;
    tfcpp_on_text       on_text_;
    void *              user_;
};

tfcpp_runtime * runtime_of(std::shared_ptr<Backend> backend) {
    auto version = backend->version();
    return new tfcpp_runtime{ std::move(backend), std::move(version) };
}

} // namespace

int          tfcpp_abi_version(void) { return TFCPP_ABI_VERSION; }
const char * tfcpp_error(void) { return g_error.c_str(); }

tfcpp_runtime * tfcpp_runtime_open(const char * name, const char * library) {
    return guarded([&]() -> tfcpp_runtime * {
        const std::string           kind = name;
        const std::filesystem::path path = library ? std::filesystem::u8path(library) : std::filesystem::path();
#ifdef TFCPP_BACKEND_ORT
        if (kind == "ort") return runtime_of(make_ort_backend(path));
#endif
#ifdef TFCPP_BACKEND_LITERT
        if (kind == "litert") return runtime_of(make_litert_backend(path));
#endif
        throw Error("this build has no runtime '" + kind + "'");
    });
}

tfcpp_runtime * tfcpp_runtime_of_ort(const void * ort_api_base) {
    return guarded([&]() -> tfcpp_runtime * {
#ifdef TFCPP_BACKEND_ORT
        return runtime_of(make_ort_backend(static_cast<const OrtApiBase *>(ort_api_base)));
#else
        (void) ort_api_base;
        throw Error("this build has no runtime 'ort'");
#endif
    });
}

const char * tfcpp_runtime_version(const tfcpp_runtime * runtime) { return runtime->version.c_str(); }
int          tfcpp_runtime_register_provider(tfcpp_runtime * runtime, const char * name, const char * library) {
    return guarded([&] { return runtime->backend->register_provider(name, std::filesystem::u8path(library)), 1; });
}
void         tfcpp_runtime_free(tfcpp_runtime * runtime) { delete runtime; }

tfcpp_model * tfcpp_model_open(const char * path) {
    return guarded([&] { return new tfcpp_model{ open_model(std::filesystem::u8path(path)) }; });
}
tfcpp_result * tfcpp_model_files(const tfcpp_model * model) {
    return guarded([&] {
        json out = json::array();
        for (const auto & f : model->source->list()) out.push_back({ { "name", f.name }, { "size", f.size } });
        return new tfcpp_result{ dump(out), {} };
    });
}
tfcpp_result * tfcpp_model_text(const tfcpp_model * model, const char * file) {
    return guarded([&] { return new tfcpp_result{ model->source->get(file)->text(), {} }; });
}
tfcpp_result * tfcpp_model_chat_text(const tfcpp_model * model, const char * chat) {
    return guarded([&] { return new tfcpp_result{ bindings::chat_text(*model->source, Ordered::parse(chat)), {} }; });
}
void tfcpp_model_free(tfcpp_model * model) { delete model; }

tfcpp_pipeline * tfcpp_pipeline_new(tfcpp_runtime * runtime, const tfcpp_model * model, const char * task, const char * options) {
    return guarded([&] {
        const json                            o = parse(options);
        std::map<std::string, ModelSourcePtr> parts;
        const json                            paths = o.value("parts", json::object());
        for (const auto & part : paths.items()) parts[part.key()] = open_model(std::filesystem::u8path(part.value().get<std::string>()));
        return new tfcpp_pipeline{ bindings::make_pipeline(task, model->source, runtime->backend, o, std::move(parts)) };
    });
}
tfcpp_result * tfcpp_pipeline_run(tfcpp_pipeline * pipeline, const char * inputs, const char * options, const tfcpp_bytes * data, size_t count, tfcpp_on_text on_text, void * user, tfcpp_cache * cache, tfcpp_stop * stop) {
    const StopToken token = stop ? stop->source.token() : StopToken(); // here, as it can be freed soon
    return guarded([&] {
        const StopScope scope(token);
        auto  result = std::make_unique<tfcpp_result>();
        Bytes bytes(*result, data, count, on_text, user);
        result->text = dump(pipeline->pipeline->run(Ordered::parse(inputs), parse(options), bytes, cache ? &cache->cache : nullptr));
        return result.release();
    });
}
tfcpp_cache * tfcpp_cache_new(const char * options) {
    return guarded([&] { return new tfcpp_cache{ bindings::HeldCache(parse(options)) }; });
}
tfcpp_cache * tfcpp_cache_load(const char * options, const char * path, const void * data, size_t size) {
    return guarded([&] {
        if (path) return new tfcpp_cache{ bindings::HeldCache(parse(options), open_file(std::filesystem::u8path(path))) };
        const auto * from  = static_cast<const uint8_t *>(data);
        const auto   bytes = std::make_shared<const std::vector<uint8_t>>(from, from + size);
        return new tfcpp_cache{ bindings::HeldCache(parse(options), memory_blob(bytes->data(), bytes->size(), bytes)) };
    });
}
tfcpp_result * tfcpp_cache_save(tfcpp_cache * cache, const char * path) {
    return guarded([&] {
        auto result = std::make_unique<tfcpp_result>();
        if (path) {
            cache->cache.save(std::filesystem::u8path(path));
        } else {
            const std::string bytes = cache->cache.bytes();
            result->data.emplace_back(bytes.begin(), bytes.end());
        }
        return result.release();
    });
}
tfcpp_result * tfcpp_cache_info(const tfcpp_cache * cache) {
    return guarded([&] { return new tfcpp_result{ dump(cache->cache.info()), {} }; });
}
int tfcpp_cache_clear(tfcpp_cache * cache) {
    return guarded([&] { return cache->cache.clear(), 1; });
}
void tfcpp_cache_free(tfcpp_cache * cache) { delete cache; }
tfcpp_stop * tfcpp_stop_new(void) {
    return guarded([] { return new tfcpp_stop; });
}
void tfcpp_stop_request(tfcpp_stop * stop) { stop->source.request(); }
void tfcpp_stop_free(tfcpp_stop * stop) { delete stop; }

void tfcpp_pipeline_free(tfcpp_pipeline * pipeline) { delete pipeline; }

tfcpp_stream * tfcpp_stream_new(tfcpp_pipeline * pipeline, int sampling_rate, const char * options) {
    return guarded([&] { return new tfcpp_stream{ pipeline->pipeline->stream(sampling_rate, parse(options)) }; });
}
tfcpp_result * tfcpp_stream_push(tfcpp_stream * stream, const float * samples, size_t count) {
    return guarded([&] {
        auto  result = std::make_unique<tfcpp_result>();
        Bytes bytes(*result, nullptr, 0, nullptr, nullptr);
        result->text = dump(bindings::push_json(*stream->stream, samples ? memory_blob(samples, count * sizeof(float)) : nullptr, bytes));
        return result.release();
    });
}
int tfcpp_stream_reset(tfcpp_stream * stream) {
    return guarded([&] { return stream->stream->reset(), 1; });
}
int tfcpp_stream_set_options(tfcpp_stream * stream, const char * options) {
    return guarded([&] { return stream->stream->set_options(bindings::vad_options(parse(options))), 1; });
}
void tfcpp_stream_free(tfcpp_stream * stream) { delete stream; }

const char * tfcpp_result_text(const tfcpp_result * result) { return result->text.c_str(); }
size_t       tfcpp_result_count(const tfcpp_result * result) { return result->data.size(); }
tfcpp_bytes  tfcpp_result_data(const tfcpp_result * result, size_t index) {
    return index < result->data.size() ? tfcpp_bytes{ result->data[index].data(), result->data[index].size() } : tfcpp_bytes{ nullptr, 0 };
}
void tfcpp_result_free(tfcpp_result * result) { delete result; }
