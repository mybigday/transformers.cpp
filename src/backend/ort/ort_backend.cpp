#include "transformers/ort.h"

#include "onnx/device_graphs.h"
#include "onnx/ep_context.h"
#include "onnx/external_data.h"
#include "onnx/in_place_caches.h"
#include "onnx/quantization.h"
#include "onnx/rewrites/attention_fusion.h"
#include "onnx/rewrites/last_position_logits.h"
#include "onnx/rewrites/linear_attention_fusion.h"
#include "onnx/rewrites/matmul_accuracy_level.h"
#include "onnx/rewrites/transposed_weights.h"
#include "source/extract.h"
#include "transformers/error.h"
#include "transformers/stop.h"
#include "utils/string.h"

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace fs = std::filesystem;

namespace transformers {

namespace {

// A function of the library that is not in its API table
using FindSymbol = std::function<void *(const char * name)>;

std::pair<const OrtApiBase *, FindSymbol> load_library(fs::path path) {
    using GetApiBase = const OrtApiBase *(ORT_API_CALL *) ();
    std::string why;
#ifdef _WIN32
    if (path.empty()) path = L"onnxruntime.dll";
    // An absolute path also searches the library's own directory, for its dependencies.
    const HMODULE handle = LoadLibraryExW(path.c_str(), nullptr, path.is_absolute() ? LOAD_WITH_ALTERED_SEARCH_PATH : 0);
    void * symbol = handle ? reinterpret_cast<void *>(GetProcAddress(handle, "OrtGetApiBase")) : nullptr;
    if (!symbol) why = "Windows error " + std::to_string(GetLastError());
#else
#    ifdef __APPLE__
    const char * const names[] = { "libonnxruntime.dylib", "libonnxruntime.1.dylib" };
#    else
    const char * const names[] = { "libonnxruntime.so", "libonnxruntime.so.1" };
#    endif
    void * handle = nullptr;
    if (!path.empty()) {
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    } else {
        for (const char * name : names) {
            if ((handle = dlopen(name, RTLD_NOW | RTLD_LOCAL))) break;
        }
    }
    void * symbol = handle ? dlsym(handle, "OrtGetApiBase") : nullptr;
    if (!symbol) {
        const char * message = dlerror();
        why                  = message ? message : "no OrtGetApiBase";
    }
#endif
    if (!symbol) {
        throw Error("cannot load ONNX Runtime" + (path.empty() ? std::string() : " from " + path.u8string()) + ": " + why);
    }
    // The library stays loaded for the life of the process: ONNX Runtime does not support unloading.
    const FindSymbol find = [handle](const char * name) {
#ifdef _WIN32
        return reinterpret_cast<void *>(GetProcAddress(handle, name));
#else
        return dlsym(handle, name);
#endif
    };
    return { reinterpret_cast<GetApiBase>(symbol)(), find };
}

// Runs `f`, reporting failures of ONNX Runtime as Error.
template <typename F> auto guarded(const char * what, F && f) -> decltype(f()) {
    try {
        return f();
    } catch (const Ort::Exception & e) {
        throw Error(std::string(what) + ": " + e.what());
    }
}

// Runs `f`, which uses `options`, so that the current StopToken ends it.
template <typename F> void stoppable(Ort::RunOptions & options, F && f) {
    const StopToken stop = current_stop();
    throw_if_stopped();
    // It would print an error for each stop. Errors are thrown anyway.
    if (stop.possible()) options.SetRunLogSeverityLevel(ORT_LOGGING_LEVEL_FATAL);
    try {
        const StopCallback end(stop, [&] { options.SetTerminate(); });
        f();
    } catch (const Ort::Exception &) {
        options.UnsetTerminate();
        if (stop.requested()) throw Cancelled();
        throw;
    }
    if (stop.requested()) options.UnsetTerminate(); // it was too late for this run
}

DType to_dtype(ONNXTensorElementDataType type) {
    return static_cast<DType>(type); // both follow onnx.TensorProto.DataType
}
static_assert(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT == static_cast<int>(DType::f32));
static_assert(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 == static_cast<int>(DType::i64));
static_assert(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 == static_cast<int>(DType::f16));
static_assert(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 == static_cast<int>(DType::bf16));

// Memory of a CPU tensor for ONNX Runtime. The tensor must outlive it.
Ort::Value wrap(Tensor & t) {
    static const Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor(cpu, t.data(), t.bytes(), t.shape().data(), t.shape().size(), static_cast<ONNXTensorElementDataType>(t.dtype()));
}

// Work on tensors in the memory of a provider, with small graphs that the same provider runs. OrtApi::CopyTensors is not enough:
// it knows only providers that are registered for the whole process, which CUDA is not when a session adds it by name.
class DeviceGraphs {
public:
    DeviceGraphs(std::shared_ptr<Ort::Env> env, Ort::SessionOptions options) : env_(std::move(env)), options_(std::move(options)) {}

    void copy(const Ort::Value & from, const Ort::Value & to) {
        const auto     session = graph(dtype_of(from), std::nullopt);
        Ort::IoBinding binding(*session);
        binding.BindInput("x", from);
        binding.BindOutput("y", to);
        session->Run(Ort::RunOptions(), binding);
    }

    // To the memory `to`, or to new memory where `from` is; then the session that is returned owns it.
    std::pair<Ort::Value, std::shared_ptr<Ort::Session>> gather(const Ort::Value & from, size_t axis, const std::vector<int64_t> & places, const Ort::Value * to) {
        auto           session = graph(dtype_of(from), axis);
        Tensor         list(DType::i32, { static_cast<int64_t>(places.size()) });
        std::transform(places.begin(), places.end(), list.as<int32_t>(), [](int64_t p) { return static_cast<int32_t>(p); });
        Ort::IoBinding binding(*session);
        binding.BindInput("x", from);
        binding.BindInput("places", wrap(list));
        if (to) binding.BindOutput("y", *to);
        else binding.BindOutput("y", from.GetTensorMemoryInfo());
        session->Run(Ort::RunOptions(), binding);
        if (to) return { Ort::Value(nullptr), nullptr };
        return { std::move(binding.GetOutputValues().at(0)), std::move(session) };
    }

private:
    static DType dtype_of(const Ort::Value & value) { return to_dtype(value.GetTensorTypeAndShapeInfo().GetElementType()); }

    std::shared_ptr<Ort::Session> graph(DType dtype, std::optional<size_t> axis) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto &                      session = sessions_[{ dtype, axis }];
        if (!session) {
            const std::string model = axis ? onnx::gather_graph(dtype, *axis) : onnx::copy_graph(dtype);
            session                 = std::make_shared<Ort::Session>(*env_, model.data(), model.size(), options_);
        }
        return session;
    }

    std::shared_ptr<Ort::Env> env_;
    Ort::SessionOptions       options_;
    std::mutex                mutex_;
    std::map<std::pair<DType, std::optional<size_t>>, std::shared_ptr<Ort::Session>> sessions_;
};

class OrtValueHolder final : public Value, public std::enable_shared_from_this<OrtValueHolder> {
public:
    // `owner` has the memory, or the allocator that made it, when that is not the session itself.
    OrtValueHolder(Ort::Value value, std::shared_ptr<Ort::Session> session, std::shared_ptr<Ort::Env> env, std::shared_ptr<DeviceGraphs> graphs, std::shared_ptr<void> owner = nullptr)
        : env_(std::move(env)), session_(std::move(session)), graphs_(std::move(graphs)), owner_(std::move(owner)), value_(std::move(value)) {}

    DType dtype() const override { return to_dtype(value_.GetTensorTypeAndShapeInfo().GetElementType()); }
    Shape shape() const override { return value_.GetTensorTypeAndShapeInfo().GetShape(); }

    bool on_cpu() const override { return value_.GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_CPU; }

    Tensor to_cpu() const override {
        return guarded("cannot read a tensor", [&] {
            if (!on_cpu()) {
                Tensor out = Tensor::uninitialized(dtype(), shape());
                if (out.count()) graphs_->copy(value_, wrap(out));
                return out;
            }
            // A run never writes to its inputs, and the Tensor keeps this value alive.
            auto self = std::const_pointer_cast<OrtValueHolder>(shared_from_this());
            return Tensor(dtype(), shape(), self->value_.GetTensorMutableRawData(), self);
        });
    }

    void * device_memory() const override { return on_cpu() ? nullptr : const_cast<void *>(value_.GetTensorRawData()); }

    const OrtValue *   get() const { return value_; }
    const Ort::Value & value() const { return value_; }

private:
    std::shared_ptr<Ort::Env>     env_;
    std::shared_ptr<Ort::Session>   session_; // its allocator owns the memory
    std::shared_ptr<DeviceGraphs>   graphs_;
    std::shared_ptr<void>           owner_;
    Ort::Value                      value_; // refers to all of them
};

std::vector<ValueInfo> describe(const std::vector<Ort::ValueInfo> & infos) {
    std::vector<ValueInfo> out;
    for (const auto & info : infos) {
        ValueInfo  v;
        const auto type = info.TypeInfo();
        v.name          = info.GetName();
        if (type.GetONNXType() == ONNX_TYPE_TENSOR) {
            const auto tensor = type.GetTensorTypeAndShapeInfo();
            v.dtype           = to_dtype(tensor.GetElementType());
            v.shape           = tensor.GetShape();
            for (const char * name : tensor.GetSymbolicDimensions()) v.dimensions.emplace_back(name ? name : "");
        }
        out.push_back(std::move(v));
    }
    return out;
}

class OrtBinding final : public Binding {
public:
    using Devices = std::map<std::string, const OrtMemoryInfo *>;

    OrtBinding(std::shared_ptr<Ort::Env> env, std::shared_ptr<Ort::Session> session, std::shared_ptr<DeviceGraphs> graphs, const Devices & devices)
        : env_(std::move(env)), session_(std::move(session)), graphs_(std::move(graphs)), devices_(devices), binding_(*session_) {}

    void input(const std::string & name, ValuePtr value) override {
        if (!value) throw Error("input '" + name + "' is null");
        guarded("cannot bind an input", [&] { bind(value, [&](const Ort::Value & v) { binding_.BindInput(name.c_str(), v); }); });
        inputs_[name] = std::move(value);
    }
    void output(const std::string & name, ValuePtr memory) override {
        if (!memory) throw Error("the memory for output '" + name + "' is null");
        guarded("cannot bind an output", [&] { bind(memory, [&](const Ort::Value & v) { binding_.BindOutput(name.c_str(), v); }); });
        Output & o = slot(name);
        o.place    = nullptr;
        o.value    = std::move(memory);
    }
    void output(const std::string & name, Place place) override {
        const auto device = devices_.find(name);
        if (device == devices_.end()) throw Error("the graph has no output '" + name + "'");
        Output & o = slot(name);
        o.place    = place == Place::device ? device->second : static_cast<const OrtMemoryInfo *>(cpu_);
        binding_.BindOutput(name.c_str(), o.place); // now, so that ONNX Runtime has the outputs in the same order
    }

    void drop_output(const std::string & name) override {
        // ONNX Runtime can only forget all of them.
        binding_.ClearBoundOutputs();
        std::vector<Output> left;
        left.swap(outputs_);
        for (auto & o : left) {
            if (o.name == name) continue;
            if (o.place) {
                binding_.BindOutput(o.name.c_str(), o.place);
            } else {
                bind(o.value, [&](const Ort::Value & v) { binding_.BindOutput(o.name.c_str(), v); });
            }
            outputs_.push_back(std::move(o));
        }
    }

    void run() override {
        guarded("inference failed", [&] {
            // Outputs without memory of ours have to be bound again: otherwise ONNX Runtime writes to
            // the value of the last run, which can be an input now or have another shape.
            bool made = false;
            for (auto & o : outputs_) {
                if (!o.place) continue;
                o.value.reset();
                binding_.BindOutput(o.name.c_str(), o.place);
                made = true;
            }
            stoppable(options_, [&] { session_->Run(options_, binding_); });
            if (!made) return;
            auto values = binding_.GetOutputValues(); // in the order in which they were bound first
            if (values.size() != outputs_.size()) throw Error("ONNX Runtime did not return all outputs");
            for (size_t i = 0; i < values.size(); ++i) {
                if (outputs_[i].place) outputs_[i].value = std::make_shared<OrtValueHolder>(std::move(values[i]), session_, env_, graphs_);
            }
        });
    }

    ValuePtr value(const std::string & name) const override {
        for (const auto & o : outputs_) {
            if (o.name == name && o.value) return o.value;
        }
        throw Error("the output '" + name + "' is not bound");
    }

private:
    struct Output {
        std::string           name;
        ValuePtr              value;
        const OrtMemoryInfo * place = nullptr; // null: `value` is memory that was given
    };

    Output & slot(const std::string & name) {
        for (auto & o : outputs_) {
            if (o.name == name) return o;
        }
        outputs_.push_back({ name, nullptr, nullptr });
        return outputs_.back();
    }

    template <typename F> static void bind(const ValuePtr & value, F && f) {
        if (const auto * held = dynamic_cast<const OrtValueHolder *>(value.get())) return f(held->value());
        Tensor t = value->to_cpu(); // the caller keeps `value`, which owns the memory
        f(wrap(t));
    }

    std::shared_ptr<Ort::Env>     env_;
    std::shared_ptr<Ort::Session> session_;
    std::shared_ptr<DeviceGraphs> graphs_;
    const Devices &               devices_; // of the session
    Ort::MemoryInfo               cpu_ = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Ort::RunOptions               options_;
    ValueMap                      inputs_;
    std::vector<Output>           outputs_;
    Ort::IoBinding                binding_;
};

// How a session reaches the memory of its providers
struct DeviceAccess {
    std::shared_ptr<DeviceGraphs> graphs;
    bool                          shared_with_npu = false; // memory that both the CPU and the NPU of Qualcomm read
};

class OrtSession final : public Session {
public:
    OrtSession(std::shared_ptr<Ort::Env> env, std::shared_ptr<Ort::Session> session, const DeviceAccess & device, std::vector<BlobPtr> keep,
               const std::map<std::string, onnx::InPlace> & in_place, const std::string & last_position_of, const std::map<std::string, Quantization> & quantizations, bool same_in_parts)
        : env_(std::move(env)), keep_(std::move(keep)), session_(std::move(session)), graphs_(device.graphs), same_in_parts_(same_in_parts) {
        inputs_  = describe(session_->GetInputs());
        outputs_ = describe(session_->GetOutputs());
        for (auto & o : outputs_) {
            if (const auto it = in_place.find(o.name); it != in_place.end()) {
                o.in_place         = it->second.input;
                o.in_place_partial = it->second.partial;
                o.in_place_masked  = it->second.masked;
            }
            if (o.name == last_position_of && o.shape.size() == 3) o.shape[1] = 1;
        }
        for (auto * infos : { &inputs_, &outputs_ }) {
            for (auto & v : *infos) {
                if (const auto it = quantizations.find(v.name); it != quantizations.end()) v.quantization = it->second;
            }
        }
        const auto in = session_->GetMemoryInfoForInputs(), out = session_->GetMemoryInfoForOutputs();
        for (size_t i = 0; i < in.size(); ++i) input_devices_[inputs_[i].name] = in[i];
        for (size_t i = 0; i < out.size(); ++i) output_devices_[outputs_[i].name] = out[i];
        if (!device.shared_with_npu) return;
        // The provider has such an allocator, but tells ONNX Runtime that its tensors are in usual CPU memory, so it has to be asked for.
        try {
            shared_ = std::make_shared<Ort::Allocator>(*session_, Ort::MemoryInfo("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeDefault));
        } catch (const Ort::Exception &) { // the provider is one that has none: usual memory works too
            return;
        }
        for (auto & o : output_devices_) o.second = shared_->GetInfo();
    }

    std::unique_ptr<Binding> bind() override {
        return guarded("cannot bind values", [&] { return std::make_unique<OrtBinding>(env_, session_, graphs_, output_devices_); });
    }

    ValuePtr allocate(const std::string & name, const Shape & shape) override {
        const DType           dtype  = input_info(name).dtype;
        const OrtMemoryInfo * device = input_devices_.at(name);
        if (shared_) return allocate(shared_, dtype, shape);
        // Not from the arena of the CPU, which rounds large blocks up and keeps them.
        if (Ort::ConstMemoryInfo(device).GetDeviceType() == OrtMemoryInfoDeviceType_CPU) return make_value(Tensor::uninitialized(dtype, shape));
        return guarded("cannot allocate device memory", [&] { return allocate(std::make_shared<Ort::Allocator>(*session_, device), dtype, shape); });
    }

    ValuePtr wrap(const std::string & name, const Shape & shape, void * memory, std::shared_ptr<void> owner) override {
        if (!memory) throw Error("the memory for input '" + name + "' is null");
        const DType           dtype  = input_info(name).dtype;
        const OrtMemoryInfo * device = input_devices_.at(name);
        if (Ort::ConstMemoryInfo(device).GetDeviceType() == OrtMemoryInfoDeviceType_CPU) return make_value(Tensor(dtype, shape, memory, std::move(owner)));
        return guarded("cannot use the memory of the application", [&] {
            auto value = Ort::Value::CreateTensor(device, memory, element_count(shape) * dtype_size(dtype), shape.data(), shape.size(), static_cast<ONNXTensorElementDataType>(dtype));
            return std::make_shared<OrtValueHolder>(std::move(value), session_, env_, graphs_, std::move(owner));
        });
    }

    ValuePtr gather(const ValuePtr & from, size_t axis, const std::vector<int64_t> & places, const ValuePtr & to) override {
        const auto * held = dynamic_cast<const OrtValueHolder *>(from.get()), *given = dynamic_cast<const OrtValueHolder *>(to.get());
        if (!held || held->on_cpu() || (to && !given)) return nullptr;
        return guarded("cannot select parts of a tensor", [&]() -> ValuePtr {
            auto [value, session] = graphs_->gather(held->value(), axis, places, given ? &given->value() : nullptr);
            if (given) return to;
            return std::make_shared<OrtValueHolder>(std::move(value), std::move(session), env_, graphs_);
        });
    }

    bool edit(const ValuePtr & memory, const std::function<void(void *)> & change) override {
        const auto * held = dynamic_cast<const OrtValueHolder *>(memory.get());
        if (!held || held->on_cpu()) return Session::edit(memory, change);
        Tensor copy = memory->to_cpu();
        change(copy.data());
        guarded("cannot write to device memory", [&] {
            if (copy.count()) graphs_->copy(transformers::wrap(copy), held->value());
        });
        return true;
    }

    const std::vector<ValueInfo> & inputs() const override { return inputs_; }
    const std::vector<ValueInfo> & outputs() const override { return outputs_; }
    bool                           same_in_parts() const override { return same_in_parts_; }

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted) override {
        return guarded("inference failed", [&] {
            std::vector<const char *>     in_names, out_names;
            std::vector<const OrtValue *> in_values;
            std::vector<Ort::Value>       wrapped; // of CPU tensors; must not reallocate
            std::vector<Tensor>           tensors;
            wrapped.reserve(feeds.size());

            for (const auto & [name, value] : feeds) {
                if (!value) throw Error("input '" + name + "' is null");
                in_names.push_back(name.c_str());
                if (const auto * held = dynamic_cast<const OrtValueHolder *>(value.get())) {
                    in_values.push_back(held->get());
                    continue;
                }
                Tensor t = value->to_cpu();
                wrapped.push_back(transformers::wrap(t));
                in_values.push_back(wrapped.back());
                tensors.push_back(std::move(t));
            }
            if (wanted.empty()) {
                for (const auto & o : outputs_) out_names.push_back(o.name.c_str());
            } else {
                for (const auto & name : wanted) out_names.push_back(name.c_str());
            }

            std::vector<OrtValue *> raw(out_names.size(), nullptr);
            Ort::RunOptions         options;
            stoppable(options, [&] {
                Ort::ThrowOnError(Ort::GetApi().Run(*session_, options, in_names.data(), in_values.data(), in_values.size(),
                                                    out_names.data(), out_names.size(), raw.data()));
            });
            std::vector<Ort::Value> owned;
            owned.reserve(raw.size());
            for (OrtValue * v : raw) owned.emplace_back(v);

            ValueMap out;
            for (size_t i = 0; i < owned.size(); ++i) {
                if (!owned[i].IsTensor()) throw Error(std::string("output '") + out_names[i] + "' is not a tensor");
                out[out_names[i]] = std::make_shared<OrtValueHolder>(std::move(owned[i]), session_, env_, graphs_);
            }
            return out;
        });
    }

private:
    ValuePtr allocate(const std::shared_ptr<Ort::Allocator> & allocator, DType dtype, const Shape & shape) const {
        return guarded("cannot allocate device memory", [&] {
            auto value = Ort::Value::CreateTensor(*allocator, shape.data(), shape.size(), static_cast<ONNXTensorElementDataType>(dtype));
            return std::make_shared<OrtValueHolder>(std::move(value), session_, env_, graphs_, allocator);
        });
    }

    std::shared_ptr<Ort::Env>     env_;
    std::vector<BlobPtr>          keep_; // memory that the session refers to
    std::shared_ptr<Ort::Session> session_;
    std::shared_ptr<DeviceGraphs> graphs_;
    bool                          same_in_parts_;
    std::vector<ValueInfo>        inputs_;
    std::vector<ValueInfo>        outputs_;
    std::shared_ptr<Ort::Allocator> shared_; // null: there is no memory that is shared with an NPU
    OrtBinding::Devices           input_devices_;
    OrtBinding::Devices           output_devices_;
};

using onnx::append_range;
using onnx::data_name;

fs::path common_directory(const fs::path & a, const fs::path & b) {
    fs::path out;
    for (auto i = a.begin(), j = b.begin(); i != a.end() && j != b.end() && *i == *j; ++i, ++j) out /= *i;
    return out;
}

class OrtBackend final : public Backend {
public:
    explicit OrtBackend(const OrtApiBase * base, FindSymbol find_symbol = {}) : find_symbol_(std::move(find_symbol)) {
        if (!base) throw Error("ONNX Runtime has no API table");
        version_             = base->GetVersionString();
        const OrtApi * api   = base->GetApi(ORT_API_VERSION);
        if (!api) {
            throw Error("ONNX Runtime " + version_ + " is too old: 1." + std::to_string(ORT_API_VERSION) + " or later is needed");
        }
        // The C++ wrapper keeps one API table for the process.
        static std::mutex           mutex;
        static const OrtApi *       current = nullptr;
        std::lock_guard<std::mutex> lock(mutex);
        if (current && current != api) throw Error("another ONNX Runtime library is already in use");
        current = api;
        Ort::InitApi(api);
        env_ = guarded("cannot start ONNX Runtime", [] { return std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "transformers"); });
    }

    std::string name() const override { return "onnxruntime"; }
    std::string version() const override { return version_; }

    std::unique_ptr<Session> load(const ModelSource & source, const std::string & file, const SessionOptions & options) override {
        auto model = source.get(file);
        return guarded(("cannot load '" + file + "'").c_str(), [&] {
            Ort::SessionOptions so;
            if (options.intra_op_threads > 0) so.SetIntraOpNumThreads(options.intra_op_threads);
            for (const auto & ep : options.providers) {
                if (ep.name != "CPU" && ep.name != "CPUExecutionProvider") append(so, ep);
            }
            // Planning the memory of a run by its shapes takes more of it on the CPU, and is not faster.
            if (std::all_of(options.providers.begin(), options.providers.end(), [](const auto & p) { return p.name == "CPU"; })) so.DisableMemPattern();
            for (const auto & [key, value] : options.config) so.AddConfigEntry(key.c_str(), value.c_str());
            const DeviceAccess device = device_access(options);
            std::string changed; // `model` may point to it
            if (const auto contexts = onnx::context_files(*model); !contexts.empty() && !options.config.count(kOrtSessionOptionEpContextFilePath)) {
                if (const auto beside = beside_contexts(source, file, *model, contexts)) {
                    so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, beside->u8string().c_str());
                } else {
                    if (options.context_dir.empty()) {
                        changed = onnx::embed_contexts(*model, [&](const std::string & name, std::string & out) { onnx::append_range(*source.get(onnx::data_name(file, name)), 0, std::nullopt, out); });
                    } else {
                        changed = onnx::rename_contexts(*model, [&](const std::string & name) { return extract_to(options.context_dir, *source.get(onnx::data_name(file, name)), ".bin").filename().u8string(); });
                        // Only its directory matters: there is no such file.
                        so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, (options.context_dir / "model.onnx").u8string().c_str());
                    }
                    model = memory_blob(changed.data(), changed.size());
                }
            }
            const auto open = [&](const Changes & changes) {
                return model->region() ? load_mapped(source, file, *model, so, device, options.last_position_of, changes) :
                                         load_memory(source, file, model, so, device, options.last_position_of, changes);
            };
            // A provider without an operator leaves it to the CPU, between parts of the graph that it runs itself. So it gets the
            // graph as it is, unless it has the operator in the form that is needed here.
            const auto only = [&](const std::set<std::string> & names) {
                return options.fuse_operators && std::all_of(options.providers.begin(), options.providers.end(), [&](const auto & p) { return names.count(p.name) > 0; });
            };
            const bool attention = only({ "CPU", "CPUExecutionProvider", "WebGPU", "WebGpuExecutionProvider" });
            const bool linear    = only({ "CPU", "CPUExecutionProvider", "CUDA", "CUDAExecutionProvider", "WebGPU", "WebGpuExecutionProvider" });
            const bool all_cpu   = std::all_of(options.providers.begin(), options.providers.end(), [](const auto & p) { return p.name == "CPU" || p.name == "CPUExecutionProvider"; });
            const bool shares    = std::none_of(options.providers.begin(), options.providers.end(), [](const auto & p) { return p.name == "WebGPU" || p.name == "WebGpuExecutionProvider"; });
            try {
                return open({ options.accuracy_level, linear, attention, shares, all_cpu });
            } catch (const MissingOperator &) { // a build with fewer operators, or numbers of another type
                if (linear && attention && !all_cpu) { // an accelerator can have only one of them
                    try {
                        return open({ options.accuracy_level, linear, false, shares, all_cpu });
                    } catch (const MissingOperator &) {
                    }
                }
                return open({ options.accuracy_level, false, false, shares, all_cpu });
            }
        });
    }

    void register_provider(const std::string & name, const fs::path & library) override {
        static std::mutex                      mutex;
        static std::map<std::string, fs::path> known;
        static std::shared_ptr<Ort::Env>       keep; // as ONNX Runtime forgets the libraries with its last environment
        const std::lock_guard<std::mutex>      lock(mutex);
        if (const auto it = known.find(name); it != known.end()) {
            if (it->second == library) return;
            throw Error("the provider '" + name + "' is registered already, from " + it->second.u8string());
        }
        env_->RegisterExecutionProviderLibrary(name.c_str(), library.native());
        known.emplace(name, library);
        keep = env_;
    }

private:
    DeviceAccess device_access(const SessionOptions & options) const {
        DeviceAccess        out;
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        for (const auto & ep : options.providers) {
            if (ep.name != "CPU" && ep.name != "CPUExecutionProvider") append(so, ep);
            const auto shared = ep.options.find("enable_htp_shared_memory_allocator");
            if ((ep.name == "QNN" || ep.name == "QNNExecutionProvider") && shared != ep.options.end() && shared->second == "1") out.shared_with_npu = true;
        }
        out.graphs = std::make_shared<DeviceGraphs>(env_, std::move(so));
        return out;
    }

    // Libraries that the application registered with ONNX Runtime come first. Then those that the runtime was built with, of which
    // two cannot be named in the usual way.
    void append(Ort::SessionOptions & so, const ExecutionProvider & ep) const {
        std::vector<Ort::ConstEpDevice> devices;
        for (const auto & device : env_->GetEpDevices()) {
            const std::string name = device.EpName();
            if (name == ep.name || name == ep.name + "ExecutionProvider") devices.push_back(device);
        }
        if (!devices.empty()) {
            // Several devices of one provider are alternatives. The options of QNN say which one; else the most specialized one is what it is for.
            const auto option = [&](const char * key) { const auto it = ep.options.find(key); return it == ep.options.end() ? std::string() : lowercase_ascii(it->second); };
            const std::string backend = option("backend_type") + option("backend_path");
            const auto        wanted  = backend.find("gpu") != std::string::npos ? OrtHardwareDeviceType_GPU : backend.find("cpu") != std::string::npos ? OrtHardwareDeviceType_CPU : OrtHardwareDeviceType_NPU;
            const auto rank = [&](const Ort::ConstEpDevice & d) { return d.Device().Type() == wanted ? 0 : d.Device().Type() == OrtHardwareDeviceType_NPU ? 1 : d.Device().Type() == OrtHardwareDeviceType_GPU ? 2 : 3; };
            devices = { *std::min_element(devices.begin(), devices.end(), [&](const auto & a, const auto & b) { return rank(a) < rank(b); }) };
            const std::unordered_map<std::string, std::string> options(ep.options.begin(), ep.options.end());
            so.AppendExecutionProvider_V2(*env_, devices, options);
        } else if (ep.name == "CUDA" || ep.name == "CUDAExecutionProvider") {
            const OrtApi &                  api = Ort::GetApi();
            OrtCUDAProviderOptionsV2 *      raw = nullptr;
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
            const std::unique_ptr<OrtCUDAProviderOptionsV2, void (*)(OrtCUDAProviderOptionsV2 *)> cuda(raw, api.ReleaseCUDAProviderOptions);
            std::vector<const char *> keys, values;
            for (const auto & [key, value] : ep.options) {
                keys.push_back(key.c_str());
                values.push_back(value.c_str());
            }
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda.get(), keys.data(), values.data(), keys.size()));
            so.AppendExecutionProvider_CUDA_V2(*cuda);
        } else if (ep.name == "NNAPI" || ep.name == "NnapiExecutionProvider") {
            using Append = OrtStatus *(ORT_API_CALL *) (OrtSessionOptions *, uint32_t);
            const auto nnapi = reinterpret_cast<Append>(find_symbol_ ? find_symbol_("OrtSessionOptionsAppendExecutionProvider_Nnapi") : nullptr);
            if (!nnapi) throw Error("this ONNX Runtime was built without NNAPI");
            const auto flags = ep.options.find("flags");
            Ort::ThrowOnError(nnapi(so, flags == ep.options.end() ? 0 : static_cast<uint32_t>(std::stoul(flags->second))));
        } else {
            so.AppendExecutionProvider(ep.name, { ep.options.begin(), ep.options.end() });
        }
    }

    struct MissingOperator {};

    struct Changes {
        int  accuracy_level   = 0;
        bool linear_attention = false;
        bool attention        = false;
        bool shares           = true;  // MultiHeadAttention can add to the memory of the cache
        bool all_cpu          = true;
    };

    std::shared_ptr<Ort::Session> open_session(const void * model, size_t size, const Ort::SessionOptions & so, const Changes & changes) const {
        try {
            return std::make_shared<Ort::Session>(*env_, model, size, so);
        } catch (const Ort::Exception & e) {
            const bool fused = changes.linear_attention || changes.attention;
            for (const char * type : { "LinearAttention", "GroupQueryAttention", "MultiHeadAttention", "RotaryEmbedding" }) {
                if (fused && std::strstr(e.what(), type)) throw MissingOperator();
            }
            throw;
        }
    }

    // The path of the model when the files that it names for a provider are next to it: the provider opens them itself.
    // It does not follow links to other directories, such as those of the Hugging Face cache.
    static std::optional<fs::path> beside_contexts(const ModelSource & source, const std::string & file, const Blob & model, const std::set<std::string> & names) {
        const auto self = model.region();
        if (!self || self->offset != 0) return std::nullopt;
        const fs::path path = fs::canonical(self->path);
        for (const auto & name : names) {
            const auto      region = source.get(data_name(file, name))->region();
            std::error_code none;
            if (!region || region->offset != 0 || fs::canonical(path.parent_path() / fs::u8path(name), none) != fs::canonical(region->path) || none) return std::nullopt;
        }
        return path;
    }

    // Changes a graph whose weights are external. `last` is SessionOptions::last_position_of, and empty
    // afterwards when the graph is not suitable. `read` is for external data, as the graph names it. Returns the caches that can be in place.
    static std::map<std::string, onnx::InPlace> prepare(std::string & model, std::string & last, const Changes & changes, const onnx::ReadData & read) {
        const auto apply = [&](const auto & rewrite) {
            if (auto changed = rewrite(*memory_blob(model.data(), model.size()))) model = std::move(*changed);
        };
        if (changes.attention) {
            // WebGPU has GroupQueryAttention only with `causal`.
            apply([&](const Blob & graph) { return onnx::fuse_attention(graph, read, !changes.all_cpu); });
            if (changes.all_cpu) apply(onnx::share_transposed_weights);
        }
        if (changes.linear_attention) apply(onnx::fuse_linear_attention);
        apply([&](const Blob & graph) { return onnx::set_accuracy_level(graph, changes.accuracy_level); });
        if (!last.empty()) {
            auto changed = onnx::keep_last_position(*memory_blob(model.data(), model.size()), last);
            if (changed) {
                model = std::move(*changed);
            } else {
                last.clear();
            }
        }
        return onnx::in_place_caches(*memory_blob(model.data(), model.size()), changes.shares);
    }

    // The weights are in files: tell ONNX Runtime the file and offset of each, and it maps them.
    std::unique_ptr<Session> load_mapped(const ModelSource & source, const std::string & file, const Blob & model, Ort::SessionOptions & so, const DeviceAccess & device, std::string last, const Changes & changes) {
        const FileRegion self = *model.region();

        // ONNX Runtime wants all files under one directory, after resolving symlinks.
        struct Data {
            fs::path path;
            uint64_t offset;
            uint64_t size;
        };
        std::map<std::string, Data> data;
        const fs::path              self_path = fs::canonical(self.path);
        fs::path                    root      = self_path.parent_path();
        for (const auto & location : onnx::external_locations(model)) {
            const auto region = source.get(data_name(file, location))->region();
            if (!region) throw Error("external data '" + location + "' is not in a file");
            Data d{ fs::canonical(region->path), region->offset, region->size };
            root = common_directory(root, d.path.parent_path());
            data.emplace(location, std::move(d));
        }
        const auto target = [&](const fs::path & path, uint64_t offset, uint64_t size) {
            return onnx::Target{ path.lexically_relative(root).generic_u8string(), offset, size };
        };

        onnx::RewriteOptions rewrite;
        rewrite.external = [&](const std::string & location) {
            const Data & d = data.at(location);
            return target(d.path, d.offset, d.size);
        };
        rewrite.self = target(self_path, self.offset, self.size);
#if defined(__arm__)
        rewrite.alignment = 8; // 32-bit ARM kernels may fault on unaligned weights
#endif
        std::string rewritten = onnx::rewrite(model, rewrite).model;
        const auto  in_place  = prepare(rewritten, last, changes, [&](const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out) {
            onnx::append_range(*open_file(root / fs::u8path(location)), offset, length, out);
        });
        so.AddConfigEntry(kOrtSessionOptionsModelExternalInitializersFileFolderPath, root.u8string().c_str());
        auto session = open_session(rewritten.data(), rewritten.size(), so, changes);
        return std::make_unique<OrtSession>(env_, std::move(session), device, std::vector<BlobPtr>(), in_place, last, onnx::quantizations(model), !onnx::rounds_by_range(model));
    }

    // The model is only in memory. Weights in external files are used in place, except those of
    // subgraphs: ONNX Runtime does not find them there, so they are copied into the model.
    std::unique_ptr<Session> load_memory(const ModelSource & source, const std::string & file, const BlobPtr & model, Ort::SessionOptions & so, const DeviceAccess & device, std::string last, const Changes & changes) {
        std::vector<BlobPtr>                   keep;
        std::vector<std::basic_string<ORTCHAR_T>> names;
        std::vector<char *>                    buffers;
        std::vector<size_t>                    sizes;
        std::set<std::string>                  used;
        std::string                            rewritten;
        const auto read = [&](const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out) {
            append_range(*source.get(data_name(file, location)), offset, length, out);
        };
        if (!onnx::external_locations(*model).empty()) {
            onnx::RewriteOptions rewrite;
            rewrite.external = [&](const std::string & location) {
                used.insert(location);
                return onnx::Target{ location, 0, source.get(data_name(file, location))->size() };
            };
            rewrite.read_nested = read;
            rewritten = onnx::rewrite(*model, rewrite).model;
        }
        for (const auto & location : used) {
            auto blob = source.get(data_name(file, location));
            if (!blob->data()) throw Error("external data '" + location + "' is not in memory");
            names.push_back(fs::u8path(location).lexically_normal().native());
            buffers.push_back(const_cast<char *>(reinterpret_cast<const char *>(blob->data())));
            sizes.push_back(static_cast<size_t>(blob->size()));
            keep.push_back(std::move(blob));
        }
        if (!names.empty()) {
            so.AddConfigEntry(kOrtSessionOptionsConfigUseExternalInitializerFileBuffersDirectly, "1");
            so.AddExternalInitializersFromFilesInMemory(names, buffers, sizes);
        }
        // Without external data, the graph stays as it is: a change would copy all weights.
        std::map<std::string, onnx::InPlace> in_place;
        if (rewritten.empty()) {
            in_place = onnx::in_place_caches(*model, changes.shares);
            last.clear();
        } else {
            in_place = prepare(rewritten, last, changes, read);
        }
        const void * data = rewritten.empty() ? static_cast<const void *>(model->data()) : rewritten.data();
        const size_t size = rewritten.empty() ? static_cast<size_t>(model->size()) : rewritten.size();
        if (!data) throw Error("the model is not in memory");
        auto session = open_session(data, size, so, changes);
        return std::make_unique<OrtSession>(env_, std::move(session), device, std::move(keep), in_place, last, onnx::quantizations(*model), !onnx::rounds_by_range(*model));
    }

    std::string               version_;
    FindSymbol                find_symbol_;
    std::shared_ptr<Ort::Env> env_;
};

} // namespace

std::shared_ptr<Backend> make_ort_backend(const OrtApiBase * api_base) {
    return std::make_shared<OrtBackend>(api_base);
}

std::shared_ptr<Backend> make_ort_backend(const fs::path & library) {
    auto [api_base, find_symbol] = load_library(library);
    return std::make_shared<OrtBackend>(api_base, std::move(find_symbol));
}

} // namespace transformers
