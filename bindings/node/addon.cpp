// The C interface as a Node.js addon. Each object runs its calls one after another on the thread pool; lib/index.js does the rest.
#include "tfcpp.h"

#include <napi.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

template <class T, void (*Free)(T *)> struct Holder {
    explicit Holder(T * value) : value(value) {}
    ~Holder() { Free(value); }
    T *        value;
    std::mutex busy; // calls of one object wait for each other
};
using Runtime  = Holder<tfcpp_runtime, tfcpp_runtime_free>;
using Model    = Holder<tfcpp_model, tfcpp_model_free>;
using Pipeline = Holder<tfcpp_pipeline, tfcpp_pipeline_free>;
using Stream   = Holder<tfcpp_stream, tfcpp_stream_free>;
using Cache    = Holder<tfcpp_cache, tfcpp_cache_free>;
using Result   = std::unique_ptr<tfcpp_result, void (*)(tfcpp_result *)>;

// A JavaScript value keeps a shared_ptr, and so does the work in progress: release() frees the object after the last call.
template <class T> Napi::Value wrap(Napi::Env env, std::shared_ptr<T> value) {
    return Napi::External<std::shared_ptr<T>>::New(env, new std::shared_ptr<T>(std::move(value)), [](Napi::Env, std::shared_ptr<T> * p) { delete p; });
}
template <class T> std::shared_ptr<T> & held(const Napi::Value & value) {
    auto & out = *value.As<Napi::External<std::shared_ptr<T>>>().Data();
    if (!out) throw Napi::Error::New(value.Env(), "it is released already");
    return out;
}

std::string text_of(const Napi::Value & value) { return value.IsString() ? value.As<Napi::String>().Utf8Value() : std::string(); }

Napi::Value to_js(Napi::Env env, const tfcpp_result * result) {
    auto data = Napi::Array::New(env);
    for (size_t i = 0; i < tfcpp_result_count(result); ++i) {
        const auto bytes  = tfcpp_result_data(result, i);
        auto       buffer = Napi::ArrayBuffer::New(env, bytes.size);
        if (bytes.size) std::memcpy(buffer.Data(), bytes.data, bytes.size);
        data.Set(static_cast<uint32_t>(i), buffer);
    }
    auto out = Napi::Object::New(env);
    out.Set("text", tfcpp_result_text(result));
    out.Set("data", data);
    return out;
}

// `work` runs on another thread and returns null after a failure; `done` makes the value of the promise.
template <class T, class Work, class Done> class Task final : public Napi::AsyncWorker {
public:
    Task(Napi::Env env, Work work, Done done) : AsyncWorker(env, "transformers.cpp"), deferred_(Napi::Promise::Deferred::New(env)), work_(std::move(work)), done_(std::move(done)) {}
    Napi::Promise start() {
        auto promise = deferred_.Promise();
        Queue();
        return promise;
    }

protected:
    void Execute() override {
        value_ = work_();
        if (!value_) SetError(tfcpp_error());
    }
    void OnOK() override {
        Napi::HandleScope scope(Env());
        deferred_.Resolve(done_(Env(), value_));
    }
    void OnError(const Napi::Error & error) override {
        Napi::HandleScope scope(Env());
        deferred_.Reject(error.Value());
    }

private:
    Napi::Promise::Deferred deferred_;
    Work                    work_;
    Done                    done_;
    T *                     value_ = nullptr;
};

template <class T, class Work, class Done> Napi::Value run(Napi::Env env, Work work, Done done) { return (new Task<T, Work, Done>(env, std::move(work), std::move(done)))->start(); }

const auto kResult = [](Napi::Env env, tfcpp_result * result) {
    const Result own(result, tfcpp_result_free);
    return to_js(env, result);
};

// openRuntime(name, library)
Napi::Value open_runtime(const Napi::CallbackInfo & info) {
    const auto name = text_of(info[0]), library = text_of(info[1]);
    auto *     runtime = tfcpp_runtime_open(name.c_str(), library.empty() ? nullptr : library.c_str());
    if (!runtime) throw Napi::Error::New(info.Env(), tfcpp_error());
    return wrap(info.Env(), std::make_shared<Runtime>(runtime));
}
Napi::Value runtime_version(const Napi::CallbackInfo & info) { return Napi::String::New(info.Env(), tfcpp_runtime_version(held<Runtime>(info[0])->value)); }

Napi::Value register_provider(const Napi::CallbackInfo & info) {
    if (!tfcpp_runtime_register_provider(held<Runtime>(info[0])->value, text_of(info[1]).c_str(), text_of(info[2]).c_str())) throw Napi::Error::New(info.Env(), tfcpp_error());
    return info.Env().Undefined();
}

// openModel(path) -> promise
Napi::Value open_model(const Napi::CallbackInfo & info) {
    return run<tfcpp_model>(
        info.Env(), [path = text_of(info[0])] { return tfcpp_model_open(path.c_str()); },
        [](Napi::Env env, tfcpp_model * model) { return wrap(env, std::make_shared<Model>(model)); });
}
Napi::Value now(Napi::Env env, tfcpp_result * result) {
    if (!result) throw Napi::Error::New(env, tfcpp_error());
    const Result own(result, tfcpp_result_free);
    return Napi::String::New(env, tfcpp_result_text(result));
}
Napi::Value model_files(const Napi::CallbackInfo & info) { return now(info.Env(), tfcpp_model_files(held<Model>(info[0])->value)); }
Napi::Value model_text(const Napi::CallbackInfo & info) { return now(info.Env(), tfcpp_model_text(held<Model>(info[0])->value, text_of(info[1]).c_str())); }
Napi::Value model_chat_text(const Napi::CallbackInfo & info) {
    return run<tfcpp_result>(
        info.Env(), [model = held<Model>(info[0]), chat = text_of(info[1])] { return tfcpp_model_chat_text(model->value, chat.c_str()); }, kResult);
}

// makePipeline(runtime, model, task, options) -> promise
Napi::Value make_pipeline(const Napi::CallbackInfo & info) {
    return run<tfcpp_pipeline>(
        info.Env(),
        [runtime = held<Runtime>(info[0]), model = held<Model>(info[1]), task = text_of(info[2]), options = text_of(info[3])] { return tfcpp_pipeline_new(runtime->value, model->value, task.c_str(), options.c_str()); },
        [](Napi::Env env, tfcpp_pipeline * pipeline) { return wrap(env, std::make_shared<Pipeline>(pipeline)); });
}

struct Text {
    size_t      input;
    std::string text;
    bool        last; // there is no more, for null
};

// What one run() shares with JavaScript
struct Run {
    std::atomic<bool>        stopped{ false }; // no more text
    std::unique_ptr<tfcpp_stop, decltype(&tfcpp_stop_free)> stop{ tfcpp_stop_new(), tfcpp_stop_free };
    Napi::ThreadSafeFunction on_text; // empty without a callback
};

void give(Run & run, Text * text) {
    const auto status = run.on_text.NonBlockingCall(text, [](Napi::Env env, Napi::Function callback, Text * part) {
        const std::unique_ptr<Text> own(part);
        if (!env) return;
        if (part->last) callback.Call({ env.Null() });
        else callback.Call({ Napi::String::New(env, part->text), Napi::Number::New(env, static_cast<double>(part->input)) });
    });
    if (status != napi_ok) delete text;
}

std::vector<uint8_t> copy_of(const Napi::Value & value) {
    const auto   view = value.As<Napi::TypedArray>();
    const auto * from = static_cast<const uint8_t *>(view.ArrayBuffer().Data()) + view.ByteOffset();
    return { from, from + view.ByteLength() };
}

// newCache(options)
Napi::Value new_cache(const Napi::CallbackInfo & info) {
    auto * cache = tfcpp_cache_new(text_of(info[0]).c_str());
    if (!cache) throw Napi::Error::New(info.Env(), tfcpp_error());
    return wrap(info.Env(), std::make_shared<Cache>(cache));
}
// loadCache(options, path | ArrayBufferView) -> promise
Napi::Value load_cache(const Napi::CallbackInfo & info) {
    const bool file = info[1].IsString();
    return run<tfcpp_cache>(
        info.Env(), [file, options = text_of(info[0]), path = text_of(info[1]), data = file ? std::vector<uint8_t>() : copy_of(info[1])] { return tfcpp_cache_load(options.c_str(), file ? path.c_str() : nullptr, data.data(), data.size()); },
        [](Napi::Env env, tfcpp_cache * cache) { return wrap(env, std::make_shared<Cache>(cache)); });
}
// saveCache(cache, path | null) -> promise
Napi::Value save_cache(const Napi::CallbackInfo & info) {
    return run<tfcpp_result>(
        info.Env(), [cache = held<Cache>(info[0]), file = info[1].IsString(), path = text_of(info[1])] { return tfcpp_cache_save(cache->value, file ? path.c_str() : nullptr); }, kResult);
}
Napi::Value cache_info(const Napi::CallbackInfo & info) { return now(info.Env(), tfcpp_cache_info(held<Cache>(info[0])->value)); }
Napi::Value clear_cache(const Napi::CallbackInfo & info) {
    if (!tfcpp_cache_clear(held<Cache>(info[0])->value)) throw Napi::Error::New(info.Env(), tfcpp_error());
    return info.Env().Undefined();
}

// run(pipeline, inputs, options, [ArrayBufferView], cache | null, on_text) -> { promise, stop }. on_text gets the text later, on the thread of JavaScript,
// and null after the last one: that can be after the promise.
Napi::Value run_pipeline(const Napi::CallbackInfo & info) {
    const Napi::Env env  = info.Env();
    auto            pipe = held<Pipeline>(info[0]);
    const auto      call = std::make_shared<Run>();

    // Copies, because JavaScript can change its arrays while the pipeline runs.
    std::vector<std::vector<uint8_t>> data;
    const auto                        views = info[3].As<Napi::Array>();
    for (uint32_t i = 0; i < views.Length(); ++i) data.push_back(copy_of(views.Get(i)));
    const auto cache   = info[4].IsExternal() ? held<Cache>(info[4]) : nullptr;
    const bool streams = info[5].IsFunction();
    if (streams) call->on_text = Napi::ThreadSafeFunction::New(env, info[5].As<Napi::Function>(), "transformers.cpp text", 0, 1);

    auto out = Napi::Object::New(env);
    out.Set("stop", Napi::Function::New(env, [call](const Napi::CallbackInfo &) {
        call->stopped = true;
        tfcpp_stop_request(call->stop.get());
    }));
    out.Set("promise", run<tfcpp_result>(
                           env,
                           [pipe, call, cache, streams, data = std::move(data), inputs = text_of(info[1]), options = text_of(info[2])] {
                               std::vector<tfcpp_bytes> bytes;
                               for (const auto & d : data) bytes.push_back({ d.data(), d.size() });
                               const auto on_text = [](void * user, size_t input, const char * text) -> int {
                                   auto & c = *static_cast<Run *>(user);
                                   if (!c.stopped && c.on_text) give(c, new Text{ input, text, false });
                                   return c.stopped ? 0 : 1;
                               };
                               tfcpp_result * result;
                               {
                                   std::lock_guard<std::mutex> lock(pipe->busy);
                                   result = tfcpp_pipeline_run(pipe->value, inputs.c_str(), options.c_str(), bytes.data(), bytes.size(), on_text, call.get(), cache ? cache->value : nullptr, call->stop.get());
                               }
                               if (streams) {
                                   give(*call, new Text{ 0, "", true });
                                   call->on_text.Release();
                               }
                               return result;
                           },
                           kResult));
    return out;
}

// openStream(pipeline, sampling_rate, options)
Napi::Value open_stream(const Napi::CallbackInfo & info) {
    auto   pipe   = held<Pipeline>(info[0]);
    auto * stream = tfcpp_stream_new(pipe->value, info[1].As<Napi::Number>().Int32Value(), text_of(info[2]).c_str());
    if (!stream) throw Napi::Error::New(info.Env(), tfcpp_error());
    return wrap(info.Env(), std::make_shared<Stream>(stream));
}
// pushStream(stream, Float32Array | null) -> promise
Napi::Value push_stream(const Napi::CallbackInfo & info) {
    const bool         ends = !info[1].IsTypedArray();
    std::vector<float> samples;
    if (!ends) {
        const auto view = info[1].As<Napi::Float32Array>();
        samples.assign(view.Data(), view.Data() + view.ElementLength());
        if (samples.empty()) samples.reserve(1); // not null, which would end the audio
    }
    return run<tfcpp_result>(
        info.Env(),
        [stream = held<Stream>(info[0]), ends, samples = std::move(samples)] {
            std::lock_guard<std::mutex> lock(stream->busy);
            static const float          none = 0;
            return tfcpp_stream_push(stream->value, ends ? nullptr : samples.empty() ? &none : samples.data(), samples.size());
        },
        kResult);
}
// setStream(stream, options | null): new options, or a new audio. After the pushes that are in progress, as it waits for them.
Napi::Value set_stream(const Napi::CallbackInfo & info) {
    auto                        stream = held<Stream>(info[0]);
    std::lock_guard<std::mutex> lock(stream->busy);
    if (!(info[1].IsString() ? tfcpp_stream_set_options(stream->value, text_of(info[1]).c_str()) : tfcpp_stream_reset(stream->value))) throw Napi::Error::New(info.Env(), tfcpp_error());
    return info.Env().Undefined();
}

template <class T> Napi::Value release(const Napi::CallbackInfo & info) {
    info[0].As<Napi::External<std::shared_ptr<T>>>().Data()->reset();
    return info.Env().Undefined();
}

Napi::Object init(Napi::Env env, Napi::Object exports) {
    const std::pair<const char *, Napi::Value (*)(const Napi::CallbackInfo &)> functions[] = {
        { "openRuntime", open_runtime }, { "runtimeVersion", runtime_version }, { "registerProvider", register_provider }, { "openModel", open_model }, { "modelFiles", model_files }, { "modelText", model_text }, { "chatText", model_chat_text },
        { "makePipeline", make_pipeline }, { "run", run_pipeline }, { "openStream", open_stream }, { "pushStream", push_stream }, { "setStream", set_stream },
        { "releaseModel", release<Model> }, { "releasePipeline", release<Pipeline> }, { "releaseStream", release<Stream> },
        { "newCache", new_cache }, { "loadCache", load_cache }, { "saveCache", save_cache }, { "cacheInfo", cache_info }, { "clearCache", clear_cache }, { "releaseCache", release<Cache> },
    };
    for (const auto & [name, function] : functions) exports.Set(name, Napi::Function::New(env, function, name));
    return exports;
}

} // namespace

NODE_API_MODULE(transformers, init)
