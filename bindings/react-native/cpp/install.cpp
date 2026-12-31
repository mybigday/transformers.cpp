// The C interface as JSI functions, the same ones that ../../node/addon.cpp has. What takes long runs on a thread of its own and ends
// with a call of done(error, result), from which index.js makes promises.
#include "install.h"

#include "tfcpp.h"

#ifdef __ANDROID__
#    include <dlfcn.h>
#endif

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace transformers::react_native {

namespace {

using namespace facebook;
using Result = std::shared_ptr<tfcpp_result>;

template <class T, void (*Free)(T *)> struct Handle final : jsi::HostObject {
    explicit Handle(T * value) : value(value, Free) {}
    std::shared_ptr<T>          value; // work in progress has it too: release() frees the object after that
    std::shared_ptr<std::mutex> busy = std::make_shared<std::mutex>();
};
using Runtime  = Handle<tfcpp_runtime, tfcpp_runtime_free>;
using Model    = Handle<tfcpp_model, tfcpp_model_free>;
using Pipeline = Handle<tfcpp_pipeline, tfcpp_pipeline_free>;
using Stream   = Handle<tfcpp_stream, tfcpp_stream_free>;
using Cache    = Handle<tfcpp_cache, tfcpp_cache_free>;

template <class T> T & handle(jsi::Runtime & rt, const jsi::Value & value) {
    auto & out = *value.asObject(rt).asHostObject<T>(rt);
    if (!out.value) throw jsi::JSError(rt, "it is released already");
    return out;
}
template <class T, class Raw> jsi::Value wrap(jsi::Runtime & rt, Raw * raw) { return jsi::Object::createFromHostObject(rt, std::make_shared<T>(raw)); }

std::string text_of(jsi::Runtime & rt, const jsi::Value & value) { return value.isString() ? value.getString(rt).utf8(rt) : std::string(); }

// The functions of JavaScript stay here, on its thread. Other threads only know their numbers.
class Callbacks : public std::enable_shared_from_this<Callbacks> {
public:
    explicit Callbacks(std::shared_ptr<react::CallInvoker> invoker) : invoker_(std::move(invoker)) {}

    int add(jsi::Runtime & rt, const jsi::Value & function) {
        functions_.emplace(++last_, function.asObject(rt).asFunction(rt));
        return last_;
    }

    // From any thread. Nothing happens when the app reloaded in the meantime.
    void later(int id, bool last, std::function<void(jsi::Runtime &, jsi::Function &)> call) {
        invoker_->invokeAsync([self = weak_from_this(), id, last, call = std::move(call)](jsi::Runtime & rt) {
            const auto callbacks = self.lock();
            const auto it        = callbacks ? callbacks->functions_.find(id) : decltype(callbacks->functions_.find(id)){};
            if (!callbacks || it == callbacks->functions_.end()) return;
            if (!last) return call(rt, it->second);
            jsi::Function function = std::move(it->second);
            callbacks->functions_.erase(it);
            call(rt, function);
        });
    }

private:
    std::shared_ptr<react::CallInvoker> invoker_;
    std::map<int, jsi::Function>        functions_;
    int                                 last_ = 0;
};

jsi::Value to_js(jsi::Runtime & rt, const tfcpp_result * result) {
    const size_t count = tfcpp_result_count(result);
    jsi::Array   data(rt, count);
    const auto   make = rt.global().getPropertyAsFunction(rt, "ArrayBuffer");
    for (size_t i = 0; i < count; ++i) {
        const auto bytes  = tfcpp_result_data(result, i);
        auto       buffer = make.callAsConstructor(rt, static_cast<double>(bytes.size)).asObject(rt);
        if (bytes.size) std::memcpy(buffer.getArrayBuffer(rt).data(rt), bytes.data, bytes.size);
        data.setValueAtIndex(rt, i, std::move(buffer));
    }
    jsi::Object out(rt);
    out.setProperty(rt, "text", jsi::String::createFromUtf8(rt, tfcpp_result_text(result)));
    out.setProperty(rt, "data", std::move(data));
    return out;
}

std::vector<uint8_t> bytes_of(jsi::Runtime & rt, const jsi::Value & view) {
    const auto   object = view.asObject(rt);
    auto         buffer = object.getPropertyAsObject(rt, "buffer").getArrayBuffer(rt);
    const auto   offset = static_cast<size_t>(object.getProperty(rt, "byteOffset").asNumber());
    const auto   size   = static_cast<size_t>(object.getProperty(rt, "byteLength").asNumber());
    if (offset + size > buffer.size(rt)) throw jsi::JSError(rt, "the array is larger than its buffer");
    const auto * from = buffer.data(rt) + offset;
    return { from, from + size };
}

[[noreturn]] void fail(jsi::Runtime & rt) { throw jsi::JSError(rt, tfcpp_error()); }

// Runs `work` on another thread, which returns null after a failure, and gives done() what `make` makes of the result. The callback
// `unused_then` is forgotten at the end.
template <class T> void start(const std::shared_ptr<Callbacks> & callbacks, int done, std::function<T *()> work, std::function<jsi::Value(jsi::Runtime &, T *)> make, int unused_then = 0) {
    std::thread([weak = std::weak_ptr<Callbacks>(callbacks), done, unused_then, work = std::move(work), make = std::move(make)] {
        T *               value = work();
        const std::string error = value ? "" : tfcpp_error();
        const auto        alive = weak.lock();
        if (!alive) return; // the app reloads: this leaks `value` rather than to free it at a bad time
        if (unused_then) alive->later(unused_then, true, [](jsi::Runtime &, jsi::Function &) {}); // after the last text
        alive->later(done, true, [value, error, make](jsi::Runtime & rt, jsi::Function & function) {
            if (value) function.call(rt, jsi::Value::null(), make(rt, value));
            else function.call(rt, jsi::String::createFromUtf8(rt, error));
        });
    }).detach();
}

jsi::Value result_value(jsi::Runtime & rt, tfcpp_result * result) {
    const Result own(result, tfcpp_result_free);
    return to_js(rt, result);
}

// Of a run, for the thread that it is on
struct Run {
    std::atomic<bool>        stopped{ false }; // no more text
    std::unique_ptr<tfcpp_stop, decltype(&tfcpp_stop_free)> stop{ tfcpp_stop_new(), tfcpp_stop_free };
    std::weak_ptr<Callbacks> callbacks;
    int                      on_text = 0;
};

int give_text(void * user, size_t input, const char * text) {
    auto & run = *static_cast<Run *>(user);
    if (run.stopped) return 0;
    if (const auto callbacks = run.on_text ? run.callbacks.lock() : nullptr) {
        callbacks->later(run.on_text, false, [input, part = std::string(text)](jsi::Runtime & rt, jsi::Function & function) {
            function.call(rt, jsi::String::createFromUtf8(rt, part), static_cast<double>(input));
        });
    }
    return 1;
}

#ifdef __ANDROID__
// The Hexagon NPU gets its libraries (libQnnHtpV*Skel.so) from the directories in ADSP_LIBRARY_PATH. They are next to this library, but
// other modules replace the variable, so this has to be done before each session.
void add_skel_directory() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void *>(&add_skel_directory), &info) || !info.dli_fname) return;
    std::string  directory = info.dli_fname;
    const size_t slash     = directory.rfind('/');
    if (slash == std::string::npos) return;
    directory.resize(slash);
    const char *      set  = std::getenv("ADSP_LIBRARY_PATH");
    const std::string list = set ? set : "";
    if ((";" + list + ";").find(";" + directory + ";") == std::string::npos) setenv("ADSP_LIBRARY_PATH", (list.empty() ? directory : list + ";" + directory).c_str(), 1);
}
#endif

} // namespace

void install(jsi::Runtime & runtime, std::shared_ptr<react::CallInvoker> invoker, const void * ort_api_base) {
    const auto  callbacks = std::make_shared<Callbacks>(std::move(invoker));
    jsi::Object module(runtime);
    const auto  add = [&](const char * name, unsigned count, std::function<jsi::Value(jsi::Runtime &, const jsi::Value *)> function) {
        module.setProperty(runtime, name, jsi::Function::createFromHostFunction(runtime, jsi::PropNameID::forAscii(runtime, name), count, [=](jsi::Runtime & rt, const jsi::Value &, const jsi::Value * args, size_t given) {
            if (given < count) throw jsi::JSError(rt, std::string(name) + "() needs " + std::to_string(count) + " arguments");
            return function(rt, args);
        }));
    };

    add("openRuntime", 2, [ort_api_base](jsi::Runtime & rt, const jsi::Value * a) {
        const auto name = text_of(rt, a[0]), library = text_of(rt, a[1]);
        auto *     out  = ort_api_base && name == "ort" && library.empty() ? tfcpp_runtime_of_ort(ort_api_base) : tfcpp_runtime_open(name.c_str(), library.empty() ? nullptr : library.c_str());
        if (!out) fail(rt);
        return wrap<Runtime>(rt, out);
    });
    add("runtimeVersion", 1, [](jsi::Runtime & rt, const jsi::Value * a) -> jsi::Value { return jsi::String::createFromUtf8(rt, tfcpp_runtime_version(handle<Runtime>(rt, a[0]).value.get())); });

    add("registerProvider", 3, [](jsi::Runtime & rt, const jsi::Value * a) {
        if (!tfcpp_runtime_register_provider(handle<Runtime>(rt, a[0]).value.get(), text_of(rt, a[1]).c_str(), text_of(rt, a[2]).c_str())) fail(rt);
        return jsi::Value::undefined();
    });

    add("openModel", 2, [callbacks](jsi::Runtime & rt, const jsi::Value * a) {
        start<tfcpp_model>(callbacks, callbacks->add(rt, a[1]), [path = text_of(rt, a[0])] { return tfcpp_model_open(path.c_str()); }, wrap<Model, tfcpp_model>);
        return jsi::Value::undefined();
    });
    const auto now = [](jsi::Runtime & rt, tfcpp_result * result) -> jsi::Value {
        if (!result) fail(rt);
        const Result own(result, tfcpp_result_free);
        return jsi::String::createFromUtf8(rt, tfcpp_result_text(result));
    };
    add("modelFiles", 1, [now](jsi::Runtime & rt, const jsi::Value * a) { return now(rt, tfcpp_model_files(handle<Model>(rt, a[0]).value.get())); });
    add("modelText", 2, [now](jsi::Runtime & rt, const jsi::Value * a) { return now(rt, tfcpp_model_text(handle<Model>(rt, a[0]).value.get(), text_of(rt, a[1]).c_str())); });
    add("chatText", 3, [callbacks](jsi::Runtime & rt, const jsi::Value * a) {
        auto model = handle<Model>(rt, a[0]).value;
        start<tfcpp_result>(callbacks, callbacks->add(rt, a[2]), [model, chat = text_of(rt, a[1])] { return tfcpp_model_chat_text(model.get(), chat.c_str()); }, result_value);
        return jsi::Value::undefined();
    });

    // makePipeline(runtime, model, task, options, done)
    add("makePipeline", 5, [callbacks](jsi::Runtime & rt, const jsi::Value * a) {
#ifdef __ANDROID__
        add_skel_directory();
#endif
        auto host  = handle<Runtime>(rt, a[0]).value;
        auto model = handle<Model>(rt, a[1]).value;
        start<tfcpp_pipeline>(
            callbacks, callbacks->add(rt, a[4]), [host, model, task = text_of(rt, a[2]), options = text_of(rt, a[3])] { return tfcpp_pipeline_new(host.get(), model.get(), task.c_str(), options.c_str()); },
            wrap<Pipeline, tfcpp_pipeline>);
        return jsi::Value::undefined();
    });

    add("newCache", 1, [](jsi::Runtime & rt, const jsi::Value * a) {
        auto * out = tfcpp_cache_new(text_of(rt, a[0]).c_str());
        if (!out) fail(rt);
        return wrap<Cache>(rt, out);
    });
    // loadCache(options, path | typed array, done)
    add("loadCache", 3, [callbacks](jsi::Runtime & rt, const jsi::Value * a) {
        const bool file = a[1].isString();
        start<tfcpp_cache>(
            callbacks, callbacks->add(rt, a[2]), [file, options = text_of(rt, a[0]), path = text_of(rt, a[1]), data = file ? std::vector<uint8_t>() : bytes_of(rt, a[1])] { return tfcpp_cache_load(options.c_str(), file ? path.c_str() : nullptr, data.data(), data.size()); },
            wrap<Cache, tfcpp_cache>);
        return jsi::Value::undefined();
    });
    // saveCache(cache, path | null, done)
    add("saveCache", 3, [callbacks](jsi::Runtime & rt, const jsi::Value * a) {
        auto cache = handle<Cache>(rt, a[0]).value;
        start<tfcpp_result>(callbacks, callbacks->add(rt, a[2]), [cache, file = a[1].isString(), path = text_of(rt, a[1])] { return tfcpp_cache_save(cache.get(), file ? path.c_str() : nullptr); }, result_value);
        return jsi::Value::undefined();
    });
    add("cacheInfo", 1, [now](jsi::Runtime & rt, const jsi::Value * a) { return now(rt, tfcpp_cache_info(handle<Cache>(rt, a[0]).value.get())); });
    add("clearCache", 1, [](jsi::Runtime & rt, const jsi::Value * a) {
        if (!tfcpp_cache_clear(handle<Cache>(rt, a[0]).value.get())) fail(rt);
        return jsi::Value::undefined();
    });

    // run(pipeline, inputs, options, [typed array], cache | null, on_text, done) -> stop
    add("run", 7, [callbacks](jsi::Runtime & rt, const jsi::Value * a) -> jsi::Value {
        auto &     pipeline = handle<Pipeline>(rt, a[0]);
        const auto run      = std::make_shared<Run>();
        const auto views    = a[3].asObject(rt).asArray(rt);
        auto       data     = std::make_shared<std::vector<std::vector<uint8_t>>>();
        for (size_t i = 0; i < views.size(rt); ++i) data->push_back(bytes_of(rt, views.getValueAtIndex(rt, i)));
        run->callbacks = callbacks;
        const std::shared_ptr<tfcpp_cache> cache = a[4].isObject() ? handle<Cache>(rt, a[4]).value : nullptr;
        if (a[5].isObject()) run->on_text = callbacks->add(rt, a[5]);
        const int done = callbacks->add(rt, a[6]);
        start<tfcpp_result>(
            callbacks, done,
            [value = pipeline.value, busy = pipeline.busy, run, data, cache, inputs = text_of(rt, a[1]), options = text_of(rt, a[2])] {
                std::vector<tfcpp_bytes> bytes;
                for (const auto & d : *data) bytes.push_back({ d.data(), d.size() });
                const std::lock_guard<std::mutex> lock(*busy);
                return tfcpp_pipeline_run(value.get(), inputs.c_str(), options.c_str(), bytes.data(), bytes.size(), give_text, run.get(), cache.get(), run->stop.get());
            },
            result_value, run->on_text);
        return jsi::Function::createFromHostFunction(rt, jsi::PropNameID::forAscii(rt, "stop"), 0, [run](jsi::Runtime &, const jsi::Value &, const jsi::Value *, size_t) {
            run->stopped = true;
            tfcpp_stop_request(run->stop.get());
            return jsi::Value::undefined();
        });
    });

    add("openStream", 3, [](jsi::Runtime & rt, const jsi::Value * a) {
        auto * out = tfcpp_stream_new(handle<Pipeline>(rt, a[0]).value.get(), static_cast<int>(a[1].asNumber()), text_of(rt, a[2]).c_str());
        if (!out) fail(rt);
        return wrap<Stream>(rt, out);
    });
    // pushStream(stream, Float32Array | null, done)
    add("pushStream", 3, [callbacks](jsi::Runtime & rt, const jsi::Value * a) {
        auto &     stream = handle<Stream>(rt, a[0]);
        const bool ends   = !a[1].isObject();
        auto       bytes  = ends ? std::vector<uint8_t>() : bytes_of(rt, a[1]);
        std::vector<float> samples(bytes.size() / sizeof(float) + 1); // never null, which would end the audio
        std::memcpy(samples.data(), bytes.data(), bytes.size() / sizeof(float) * sizeof(float));
        start<tfcpp_result>(
            callbacks, callbacks->add(rt, a[2]),
            [value = stream.value, busy = stream.busy, ends, samples = std::move(samples)] {
                const std::lock_guard<std::mutex> lock(*busy);
                return tfcpp_stream_push(value.get(), ends ? nullptr : samples.data(), samples.size() - 1);
            },
            result_value);
        return jsi::Value::undefined();
    });
    add("setStream", 2, [](jsi::Runtime & rt, const jsi::Value * a) {
        auto &                            stream = handle<Stream>(rt, a[0]);
        const std::lock_guard<std::mutex> lock(*stream.busy);
        if (!(a[1].isString() ? tfcpp_stream_set_options(stream.value.get(), text_of(rt, a[1]).c_str()) : tfcpp_stream_reset(stream.value.get()))) fail(rt);
        return jsi::Value::undefined();
    });

    const auto release = [&](const char * name, auto type) {
        using T = typename decltype(type)::type;
        add(name, 1, [](jsi::Runtime & rt, const jsi::Value * a) {
            a[0].asObject(rt).asHostObject<T>(rt)->value.reset();
            return jsi::Value::undefined();
        });
    };
    release("releaseModel", std::common_type<Model>());
    release("releasePipeline", std::common_type<Pipeline>());
    release("releaseStream", std::common_type<Stream>());
    release("releaseCache", std::common_type<Cache>());

    runtime.global().setProperty(runtime, "__transformersCpp", module);
}

} // namespace transformers::react_native
