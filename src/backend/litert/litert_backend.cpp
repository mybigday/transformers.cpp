#include "transformers/litert.h"

#include "tflite/cache_length.h"
#include "tflite/external_weights.h"
#include "tflite/operators.h"
#include "transformers/error.h"
#include "transformers/stop.h"
#include "utils/string.h"

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <new>
#include <thread>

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

// The functions of the library that are used
struct Api {
#define TFCPP_LITERT_FUNCTIONS(X)                                                                                                  \
    X(GetRuntimeAbiVersion) X(CreateEnvironment) X(DestroyEnvironment) X(CreateOptions) X(DestroyOptions)                          \
    X(SetOptionsHardwareAccelerators) X(CreateOpaqueOptions) X(DestroyOpaqueOptions) X(AddOpaqueOptions) X(CreateModelFromBuffer)  \
    X(DestroyModel) X(GetNumModelSignatures) X(GetModelSignature) X(GetSignatureKey) X(GetNumSignatureInputs)                      \
    X(GetSignatureInputName) X(GetSignatureInputTensorByIndex) X(GetNumSignatureOutputs) X(GetSignatureOutputName)                 \
    X(GetSignatureOutputTensorByIndex) X(GetTensorTypeId) X(GetRankedTensorType) X(GetQuantizationTypeId)                          \
    X(GetPerTensorQuantization) X(CreateCompiledModel) X(DestroyCompiledModel) X(CompiledModelResizeInputTensorNonStrict)                   \
    X(GetCompiledModelInputBufferRequirements) X(GetCompiledModelOutputBufferRequirements)                                         \
    X(GetCompiledModelOutputTensorLayouts) X(RunCompiledModel) X(CreateTensorBufferFromHostMemory)                                 \
    X(SetCompiledModelCancellationFunction) X(CreateManagedTensorBufferFromRequirements) X(LockTensorBuffer) X(UnlockTensorBuffer) X(DestroyTensorBuffer) X(ClearTensorBuffer) \
    X(GetTensorBufferRequirementsBufferSize) X(GetTensorBufferRequirementsSupportedTensorBufferType)         \
    X(CompiledModelGetDelegationMetrics) X(GetNumDelegationMetricsAccelerators) X(GetDelegationMetricsAccelerator)                 \
    X(GetAcceleratorDelegationMetricsHardwareType) X(GetAcceleratorDelegationMetricsDelegatedNodeCount)
#define X(name) decltype(&LiteRt##name) name = nullptr;
    TFCPP_LITERT_FUNCTIONS(X)
#undef X

    explicit Api(const fs::path & path) {
        // The library stays loaded for the life of the process.
#ifdef _WIN32
        const fs::path name   = path.empty() ? fs::path(L"libLiteRt.dll") : path;
        const HMODULE  handle = LoadLibraryExW(name.c_str(), nullptr, name.is_absolute() ? LOAD_WITH_ALTERED_SEARCH_PATH : 0);
        const auto     symbol = [&](const char * function) { return reinterpret_cast<void *>(GetProcAddress(handle, function)); };
        const auto     why    = handle ? std::string() : "Windows error " + std::to_string(GetLastError());
#else
#    ifdef __APPLE__
        const fs::path name = path.empty() ? fs::path("libLiteRt.dylib") : path;
#    else
        const fs::path name = path.empty() ? fs::path("libLiteRt.so") : path;
#    endif
        void * const handle = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
        const auto   symbol = [&](const char * function) { return dlsym(handle, function); };
        const char * message = handle ? nullptr : dlerror();
        const auto   why     = std::string(message ? message : "");
#endif
        if (!handle) throw Error("cannot load LiteRT from " + utf8(name) + ": " + why);
#define X(name)                                                              \
    name = reinterpret_cast<decltype(name)>(symbol("LiteRt" #name));         \
    if (!name) throw Error("LiteRT is too old: it has no LiteRt" #name "()");
        TFCPP_LITERT_FUNCTIONS(X)
#undef X
    }
};

std::string status_name(LiteRtStatus status) {
    switch (status) {
        case kLiteRtStatusErrorInvalidArgument: return "invalid argument";
        case kLiteRtStatusErrorMemoryAllocationFailure: return "out of memory";
        case kLiteRtStatusErrorRuntimeFailure: return "runtime failure";
        case kLiteRtStatusErrorMissingInputTensor: return "missing input";
        case kLiteRtStatusErrorUnsupported: return "not supported";
        case kLiteRtStatusErrorNotFound: return "not found";
        case kLiteRtStatusErrorFileIO: return "cannot read a file";
        case kLiteRtStatusErrorInvalidFlatbuffer: return "invalid model";
        case kLiteRtStatusErrorCompilation: return "cannot compile the model";
        default: return "status " + std::to_string(static_cast<int>(status));
    }
}

void check(LiteRtStatus status, const char * what) {
    if (status != kLiteRtStatusOk) throw Error(std::string(what) + ": LiteRT: " + status_name(status));
}

struct Type {
    LiteRtElementType litert;
    DType             dtype;
};
constexpr Type kTypes[] = {
    { kLiteRtElementTypeFloat32, DType::f32 }, { kLiteRtElementTypeFloat16, DType::f16 }, { kLiteRtElementTypeFloat64, DType::f64 },  { kLiteRtElementTypeBFloat16, DType::bf16 },
    { kLiteRtElementTypeInt8, DType::i8 },     { kLiteRtElementTypeInt16, DType::i16 },   { kLiteRtElementTypeInt32, DType::i32 },    { kLiteRtElementTypeInt64, DType::i64 },
    { kLiteRtElementTypeUInt8, DType::u8 },    { kLiteRtElementTypeUInt16, DType::u16 },  { kLiteRtElementTypeUInt32, DType::u32 },   { kLiteRtElementTypeUInt64, DType::u64 },
    { kLiteRtElementTypeBool, DType::boolean }, { kLiteRtElementTypeTfString, DType::string },
};

LiteRtRankedTensorType tensor_type(DType dtype, const Shape & shape) {
    LiteRtRankedTensorType out{};
    for (const auto & t : kTypes) {
        if (t.dtype == dtype) out.element_type = t.litert;
    }
    if (shape.size() > LITERT_TENSOR_MAX_RANK) throw Error("LiteRT takes tensors of up to " + std::to_string(LITERT_TENSOR_MAX_RANK) + " dimensions");
    out.layout.rank = static_cast<unsigned>(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] > INT32_MAX) throw Error("tensor shape is too large");
        out.layout.dimensions[i] = static_cast<int32_t>(shape[i]);
    }
    return out;
}

Shape shape_of(const LiteRtLayout & layout) { return Shape(layout.dimensions, layout.dimensions + layout.rank); }

constexpr size_t kAlignment = LITERT_HOST_MEMORY_BUFFER_ALIGNMENT;

bool is_aligned(const Tensor & t) { return reinterpret_cast<uintptr_t>(t.data()) % kAlignment == 0; }

// Zeros, with room after them that vector code may read.
Tensor aligned_tensor(DType dtype, const Shape & shape, size_t least = 0) {
    constexpr size_t kRoom = 64;
    const size_t     size  = std::max(element_count(shape) * dtype_size(dtype), least) + kRoom;
    void * const     data  = ::operator new(size, std::align_val_t(kAlignment));
    std::memset(data, 0, size);
    return Tensor(dtype, shape, data, std::shared_ptr<void>(data, [](void * p) { ::operator delete(p, std::align_val_t(kAlignment)); }));
}

// What all signatures of a model share. The order is that in which they are made.
struct Loaded {
    std::shared_ptr<const Api> api;
    std::vector<BlobPtr>       keep;
    std::string                rewritten;
    LiteRtEnvironment          environment = nullptr;
    LiteRtModel                model       = nullptr;
    LiteRtOptions              options     = nullptr;
    LiteRtCompiledModel        compiled    = nullptr;
    bool                       only_cpu    = true;
    bool                       for_npu     = false; // compiled for one
    std::mutex                 mutex; // a compiled model runs one signature at a time
    StopToken                  stop;  // of the run

    Loaded() = default;
    Loaded(const Loaded &)             = delete;
    Loaded & operator=(const Loaded &) = delete;
    ~Loaded() {
        if (compiled) api->DestroyCompiledModel(compiled);
        if (options) api->DestroyOptions(options);
        if (model) api->DestroyModel(model);
        if (environment) api->DestroyEnvironment(environment);
    }
};

// A LiteRtTensorBuffer: either memory of a CPU tensor, or memory of an accelerator.
class LiteRtBuffer {
public:
    // The tensor must be aligned.
    LiteRtBuffer(std::shared_ptr<Loaded> loaded, Tensor tensor) : loaded_(std::move(loaded)), tensor_(std::move(tensor)) {
        const auto type = tensor_type(tensor_.dtype(), tensor_.shape());
        check(loaded_->api->CreateTensorBufferFromHostMemory(&type, tensor_.data(), tensor_.bytes(), nullptr, &buffer_), "cannot use a tensor");
    }
    LiteRtBuffer(std::shared_ptr<Loaded> loaded, DType dtype, const Shape & shape, LiteRtTensorBufferRequirements requirements) : loaded_(std::move(loaded)) {
        const auto type = tensor_type(dtype, shape);
        check(loaded_->api->CreateManagedTensorBufferFromRequirements(loaded_->environment, &type, requirements, &buffer_), "cannot allocate device memory");
    }
    ~LiteRtBuffer() { loaded_->api->DestroyTensorBuffer(buffer_); }
    LiteRtBuffer(const LiteRtBuffer &)             = delete;
    LiteRtBuffer & operator=(const LiteRtBuffer &) = delete;

    LiteRtTensorBuffer get() const { return buffer_; }

    void read(void * to, size_t size) const { locked(kLiteRtTensorBufferLockModeRead, [&](void * memory) { std::memcpy(to, memory, size); }); }
    void write(const void * from, size_t size) { locked(kLiteRtTensorBufferLockModeWrite, [&](void * memory) { std::memcpy(memory, from, size); }); }
    void edit(const std::function<void(void *)> & change) { locked(kLiteRtTensorBufferLockModeReadWrite, change); }
    void clear() { check(loaded_->api->ClearTensorBuffer(buffer_), "cannot clear device memory"); }

private:
    template <typename F> void locked(LiteRtTensorBufferLockMode mode, F && f) const {
        void * memory = nullptr;
        check(loaded_->api->LockTensorBuffer(buffer_, &memory, mode), "cannot access device memory");
        f(memory);
        check(loaded_->api->UnlockTensorBuffer(buffer_), "cannot access device memory");
    }

    std::shared_ptr<Loaded> loaded_;
    Tensor                  tensor_;
    LiteRtTensorBuffer      buffer_ = nullptr;
};

// A tensor in the memory of an accelerator
class DeviceValue final : public Value {
public:
    DeviceValue(std::shared_ptr<LiteRtBuffer> buffer, DType dtype, Shape shape) : buffer_(std::move(buffer)), dtype_(dtype), shape_(std::move(shape)) {}

    DType  dtype() const override { return dtype_; }
    Shape  shape() const override { return shape_; }
    bool   on_cpu() const override { return false; }
    Tensor to_cpu() const override {
        Tensor out = Tensor::uninitialized(dtype_, shape_);
        buffer_->read(out.data(), out.bytes());
        return out;
    }
    const std::shared_ptr<LiteRtBuffer> & buffer() const { return buffer_; }

private:
    std::shared_ptr<LiteRtBuffer> buffer_;
    DType                         dtype_;
    Shape                         shape_;
};

struct Signature {
    LiteRtParamIndex       index = 0;
    std::string            name;
    std::vector<ValueInfo> inputs, outputs;
    std::vector<Shape>     now; // of the inputs, as the runtime has them; guarded by Loaded::mutex
};

size_t index_of(const std::vector<ValueInfo> & infos, const std::string & name, const char * kind) {
    for (size_t i = 0; i < infos.size(); ++i) {
        if (infos[i].name == name) return i;
    }
    throw Error(std::string("the graph has no ") + kind + " '" + name + "'");
}

class LiteRtBinding final : public Binding {
public:
    LiteRtBinding(std::shared_ptr<Loaded> loaded, std::shared_ptr<Signature> signature)
        : loaded_(std::move(loaded)), signature_(std::move(signature)), inputs_(signature_->inputs.size()), outputs_(signature_->outputs.size()) {}

    void input(const std::string & name, ValuePtr value) override {
        if (!value) throw Error("input '" + name + "' is null");
        const size_t      i    = index_of(signature_->inputs, name, "input");
        const ValueInfo & info = signature_->inputs[i];
        const Shape       shape = value->shape();
        bool              fits = shape.size() == info.shape.size();
        for (size_t d = 0; fits && d < shape.size(); ++d) fits = info.shape[d] < 0 || info.shape[d] == shape[d];
        if (value->dtype() != info.dtype || !fits) throw Error("the input '" + name + "' has the wrong type or shape");
        inputs_[i] = { std::move(value), nullptr, false };
    }
    void output(const std::string & name, ValuePtr memory) override {
        if (!memory) throw Error("the memory for output '" + name + "' is null");
        outputs_[index_of(signature_->outputs, name, "output")] = Output(std::move(memory), Output::given);
    }
    void output(const std::string & name, Place place) override {
        outputs_[index_of(signature_->outputs, name, "output")] = Output(nullptr, place == Place::cpu ? Output::cpu : Output::device);
    }
    void drop_output(const std::string & name) override { outputs_[index_of(signature_->outputs, name, "output")] = {}; }

    void run() override {
        std::lock_guard<std::mutex> lock(loaded_->mutex);
        const Api &                 api = *loaded_->api;
        Signature &                 s   = *signature_;
        bool                        resized = false;
        for (size_t i = 0; i < inputs_.size(); ++i) {
            if (!inputs_[i].value) throw Error("the graph needs the input '" + s.inputs[i].name + "'");
            const Shape shape = inputs_[i].value->shape();
            if (shape == s.now[i]) continue;
            std::vector<int> dims;
            for (const int64_t d : shape) dims.push_back(static_cast<int>(d));
            check(api.CompiledModelResizeInputTensorNonStrict(loaded_->compiled, s.index, i, dims.data(), dims.size()), ("cannot change the shape of '" + s.inputs[i].name + "'").c_str());
            s.now[i] = shape;
            resized  = true;
        }
        std::vector<LiteRtLayout> layouts(outputs_.size());
        if (!layouts.empty()) check(api.GetCompiledModelOutputTensorLayouts(loaded_->compiled, s.index, layouts.size(), layouts.data(), resized), "cannot find the shapes of the outputs");

        std::vector<LiteRtTensorBuffer> in, out;
        for (size_t i = 0; i < inputs_.size(); ++i) in.push_back(prepare(i));
        for (size_t i = 0; i < outputs_.size(); ++i) out.push_back(prepare(i, shape_of(layouts[i])));
        throw_if_stopped();
        loaded_->stop      = current_stop();
        const auto status  = api.RunCompiledModel(loaded_->compiled, s.index, in.size(), in.data(), out.size(), out.data());
        const bool stopped = std::exchange(loaded_->stop, {}).requested();
        if (status != kLiteRtStatusOk && stopped) throw Cancelled();
        check(status,
              loaded_->for_npu ? "inference on the NPU failed (its library is missing, or the model is for another chip)" : "inference failed");

        for (size_t i = 0; i < outputs_.size(); ++i) {
            Output & o = outputs_[i];
            if (o.kind == Output::given && !loaded_->only_cpu && o.value->on_cpu()) {
                Tensor to = o.value->to_cpu();
                o.buffer->read(to.data(), to.bytes());
            } else if (o.kind == Output::given && o.copy.data()) {
                Tensor to = o.value->to_cpu();
                std::memcpy(to.data(), o.copy.data(), to.bytes());
            } else if (o.kind == Output::cpu && !loaded_->only_cpu) {
                o.value = make_value(DeviceValue(o.buffer, s.outputs[i].dtype, shape_of(layouts[i])).to_cpu());
            }
        }
    }

    ValuePtr value(const std::string & name) const override {
        const Output & o = outputs_[index_of(signature_->outputs, name, "output")];
        if (o.kind == Output::unused || !o.value) throw Error("the output '" + name + "' is not bound");
        return o.value;
    }

private:
    struct Input {
        ValuePtr                      value;
        std::shared_ptr<LiteRtBuffer> buffer;
        bool                          copied = false; // the buffer is a copy, made again for each run as the value may have changed
        std::optional<bool>           dropped = {};   // see is_dropped()
    };
    struct Output {
        enum Kind { unused, given, cpu, device };
        Output() = default;
        Output(ValuePtr v, Kind k) : value(std::move(v)), kind(k) {}

        ValuePtr                      value;
        Kind                          kind = unused;
        std::shared_ptr<LiteRtBuffer> buffer;
        Shape  shape; // of the buffer
        Tensor copy;  // what the runtime writes, when `value` is not aligned
    };

    LiteRtTensorBuffer prepare(size_t i) {
        Input &           in   = inputs_[i];
        const ValueInfo & info = signature_->inputs[i];
        if (const auto * device = dynamic_cast<const DeviceValue *>(in.value.get())) {
            in.buffer = device->buffer();
            if (!in.dropped) in.dropped = is_dropped(i);
            return *in.dropped ? nullptr : in.buffer->get();
        }
        if (in.buffer && !in.copied) return in.buffer->get();
        const Tensor from = in.value->to_cpu();
        if (loaded_->only_cpu && is_aligned(from)) {
            in.buffer = std::make_shared<LiteRtBuffer>(loaded_, from);
            return in.buffer->get();
        }
        if (!in.buffer) {
            in.copied = true;
            if (loaded_->only_cpu) {
                in.buffer = std::make_shared<LiteRtBuffer>(loaded_, aligned_tensor(from.dtype(), from.shape()));
            } else {
                LiteRtTensorBufferRequirements needs = nullptr;
                check(loaded_->api->GetCompiledModelInputBufferRequirements(loaded_->compiled, signature_->index, i, &needs), "cannot find the memory for an input");
                in.buffer = std::make_shared<LiteRtBuffer>(loaded_, info.dtype, from.shape(), needs);
            }
        }
        in.buffer->write(from.data(), from.bytes());
        return in.buffer->get();
    }

    LiteRtTensorBuffer prepare(size_t i, const Shape & shape) {
        Output &          o    = outputs_[i];
        const ValueInfo & info = signature_->outputs[i];
        if (o.kind == Output::given) {
            if (o.buffer) return o.buffer->get();
            if (o.value->dtype() != info.dtype || o.value->shape() != shape) throw Error("the output '" + info.name + "' does not fit the memory that is bound to it");
            if (const auto * device = dynamic_cast<const DeviceValue *>(o.value.get())) {
                o.buffer = device->buffer();
                return o.buffer->get();
            }
            if (!loaded_->only_cpu) { // it is copied after each run
                o.buffer = on_device(i, shape);
                return o.buffer->get();
            }
            const Tensor to = o.value->to_cpu();
            if (!is_aligned(to)) o.copy = aligned_tensor(info.dtype, shape);
            o.buffer = std::make_shared<LiteRtBuffer>(loaded_, o.copy.data() ? o.copy : to);
            return o.buffer->get();
        }
        // What is not wanted needs memory too, but always the same.
        if (o.kind == Output::unused && o.buffer && o.shape == shape) return o.buffer->get();
        o.shape = shape;
        if (loaded_->only_cpu) {
            LiteRtTensorBufferRequirements needs = nullptr;
            check(loaded_->api->GetCompiledModelOutputBufferRequirements(loaded_->compiled, signature_->index, i, &needs), "cannot find the memory for an output");
            size_t size = 0;
            check(loaded_->api->GetTensorBufferRequirementsBufferSize(needs, &size), "cannot find the memory for an output");
            const Tensor to = aligned_tensor(info.dtype, shape, size);
            o.buffer        = std::make_shared<LiteRtBuffer>(loaded_, to);
            o.value         = make_value(to);
        } else {
            o.buffer = on_device(i, shape);
            o.value  = std::make_shared<DeviceValue>(o.buffer, info.dtype, shape);
        }
        return o.buffer->get();
    }

    // The GPU has no input for a cache that its operators write in place: it is the memory of the output. The runtime then asks
    // for CPU memory for the input only, and takes none as well.
    bool is_dropped(size_t input) const {
        const auto & name    = signature_->inputs[input].name;
        const auto & outputs = signature_->outputs;
        const auto   written = std::find_if(outputs.begin(), outputs.end(), [&](const ValueInfo & o) { return o.in_place == name; });
        if (written == outputs.end()) return false;
        LiteRtTensorBufferRequirements needs = nullptr;
        check(loaded_->api->GetCompiledModelOutputBufferRequirements(loaded_->compiled, signature_->index, written - outputs.begin(), &needs), "cannot find the memory for an output");
        if (is_host(needs)) return false;
        check(loaded_->api->GetCompiledModelInputBufferRequirements(loaded_->compiled, signature_->index, input, &needs), "cannot find the memory for an input");
        return is_host(needs);
    }

    bool is_host(LiteRtTensorBufferRequirements needs) const {
        LiteRtTensorBufferType type = kLiteRtTensorBufferTypeUnknown;
        check(loaded_->api->GetTensorBufferRequirementsSupportedTensorBufferType(needs, 0, &type), "cannot find the memory for a tensor");
        return type == kLiteRtTensorBufferTypeHostMemory;
    }

    std::shared_ptr<LiteRtBuffer> on_device(size_t output, const Shape & shape) const {
        LiteRtTensorBufferRequirements needs = nullptr;
        check(loaded_->api->GetCompiledModelOutputBufferRequirements(loaded_->compiled, signature_->index, output, &needs), "cannot find the memory for an output");
        return std::make_shared<LiteRtBuffer>(loaded_, signature_->outputs[output].dtype, shape, needs);
    }

    std::shared_ptr<Loaded>    loaded_;
    std::shared_ptr<Signature> signature_;
    std::vector<Input>         inputs_;
    std::vector<Output>        outputs_;
};

class LiteRtSession final : public Session {
public:
    using Signatures = std::vector<std::shared_ptr<Signature>>;

    LiteRtSession(std::shared_ptr<Loaded> loaded, std::shared_ptr<const Signatures> all, size_t index) : loaded_(std::move(loaded)), all_(std::move(all)), signature_(all_->at(index)) {}

    const std::vector<ValueInfo> & inputs() const override { return signature_->inputs; }
    const std::vector<ValueInfo> & outputs() const override { return signature_->outputs; }

    std::vector<std::string> signatures() const override {
        std::vector<std::string> names;
        for (const auto & s : *all_) names.push_back(s->name);
        return names;
    }
    std::shared_ptr<Session> signature(const std::string & name) override {
        for (size_t i = 0; i < all_->size(); ++i) {
            if ((*all_)[i]->name == name) return std::make_shared<LiteRtSession>(loaded_, all_, i);
        }
        return Session::signature(name);
    }

    std::unique_ptr<Binding> bind() override { return std::make_unique<LiteRtBinding>(loaded_, signature_); }

    ValuePtr allocate(const std::string & name, const Shape & shape) override {
        const size_t i     = index_of(signature_->inputs, name, "input");
        const DType  dtype = signature_->inputs[i].dtype;
        if (loaded_->only_cpu) return make_value(aligned_tensor(dtype, shape));
        LiteRtTensorBufferRequirements needs = nullptr;
        // Of a cache that is written in place, only the output is sure to say which memory it needs: see is_dropped().
        const auto & outputs = signature_->outputs;
        const auto   written = std::find_if(outputs.begin(), outputs.end(), [&](const ValueInfo & o) { return o.in_place == name; });
        if (written != outputs.end()) {
            check(loaded_->api->GetCompiledModelOutputBufferRequirements(loaded_->compiled, signature_->index, written - outputs.begin(), &needs), "cannot find the memory for an output");
        } else {
            check(loaded_->api->GetCompiledModelInputBufferRequirements(loaded_->compiled, signature_->index, i, &needs), "cannot find the memory for an input");
        }
        auto buffer = std::make_shared<LiteRtBuffer>(loaded_, dtype, shape, needs);
        buffer->clear();
        return std::make_shared<DeviceValue>(std::move(buffer), dtype, shape);
    }

    bool edit(const ValuePtr & memory, const std::function<void(void *)> & change) override {
        const auto * device = dynamic_cast<const DeviceValue *>(memory.get());
        if (!device) return Session::edit(memory, change);
        device->buffer()->edit(change);
        return true;
    }

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted) override {
        LiteRtBinding            binding(loaded_, signature_);
        std::vector<std::string> names = wanted;
        if (names.empty()) {
            for (const auto & o : signature_->outputs) names.push_back(o.name);
        }
        for (const auto & [name, value] : feeds) binding.input(name, value);
        for (const auto & name : names) binding.output(name, Place::device);
        binding.run();
        ValueMap out;
        for (const auto & name : names) out[name] = binding.value(name);
        return out;
    }

private:
    std::shared_ptr<Loaded>           loaded_;
    std::shared_ptr<const Signatures> all_;
    std::shared_ptr<Signature>        signature_;
};

class LiteRtBackend final : public Backend {
public:
    explicit LiteRtBackend(const fs::path & library) : api_(std::make_shared<Api>(library)), directory_(utf8(library.parent_path())) {
        const char * version = nullptr;
        check(api_->GetRuntimeAbiVersion(&version), "cannot start LiteRT");
        version_ = version ? version : "";
    }

    std::string name() const override { return "litert"; }
    std::string version() const override { return version_; }
    std::string graph_extension() const override { return ".tflite"; }

    std::unique_ptr<Session> load(const ModelSource & source, const std::string & file, const SessionOptions & options) override {
        const auto loaded = std::make_shared<Loaded>();
        loaded->api       = api_;
        const auto what   = "cannot load '" + file + "'";

        const auto model = source.get(file);
        if (!model->data()) throw Error(what + ": it is not in memory");
        const void * data = model->data();
        auto         size = static_cast<size_t>(model->size());
        if (!tflite::weight_files(*model).empty()) {
            loaded->rewritten = tflite::place_weights(*model, [&](const std::string & weights) { return weights_of(source, file, weights); });
            data              = loaded->rewritten.data();
            size              = loaded->rewritten.size();
        } else {
            loaded->keep.push_back(model);
        }

        const auto operators = tflite::custom_operators(*model);
        tflite::refuse_tensorflow(operators, what);
        loaded->for_npu = std::find(operators.begin(), operators.end(), "DISPATCH_OP") != operators.end();
        LiteRtSession::Signatures signatures;
        start(*loaded, data, size, nullptr, what);
        describe(*loaded, signatures, what);
        if (const int64_t open = open_length(signatures)) {
            // The runtime writes the length into the model, so that must be in memory of its own.
            const int64_t most = std::min<int64_t>(open, static_cast<int64_t>(options.cache_length));
            if (most < 1) throw Error("cache_length is 0");
            if (loaded->rewritten.empty()) loaded->rewritten.assign(static_cast<const char *>(data), size);
            // Attention goes over the whole cache, so it begins short where it can grow. An accelerator cannot change it.
            std::vector<size_t> choices;
            const bool          on_cpu = std::all_of(options.providers.begin(), options.providers.end(), [](const auto & p) { return p.name == "CPU"; });
            for (int64_t n = kFirstLength; n < most; n *= 2) choices.push_back(static_cast<size_t>(n));
            const bool    grows  = on_cpu && !choices.empty() && tflite::free_length(loaded->rewritten, open);
            const int64_t length = grows ? kFirstLength : most;
            choices.push_back(static_cast<size_t>(most));
            std::vector<uint64_t> memory((offsetof(LiteRtMagicNumberConfigs, configs) + sizeof(LiteRtMagicNumberConfig) + 7) / 8);
            auto * const          lengths = reinterpret_cast<LiteRtMagicNumberConfigs *>(memory.data());
            lengths->num_configs          = 1;
            lengths->configs[0]           = { open, length, nullptr };
            start(*loaded, loaded->rewritten.data(), loaded->rewritten.size(), lengths, what);
            compile(*loaded, options, signatures, what);
            const LiteRtSession::Signatures as_open = std::move(signatures);
            describe(*loaded, signatures, what);
            for (size_t i = 0; i < signatures.size(); ++i) {
                Signature & s = *signatures[i];
                const auto  set = [&](std::vector<ValueInfo> & infos, const std::vector<ValueInfo> & before) {
                    for (size_t k = 0; k < infos.size(); ++k) {
                        for (size_t d = 0; d < infos[k].shape.size(); ++d) {
                            if (before.at(k).shape.at(d) != open) continue;
                            infos[k].shape[d] = grows ? -1 : length;
                            if (grows && !infos[k].in_place.empty()) infos[k].in_place_lengths = choices;
                        }
                    }
                };
                set(s.inputs, as_open.at(i)->inputs);
                set(s.outputs, as_open.at(i)->outputs);
                for (auto & shape : s.now) std::replace(shape.begin(), shape.end(), open, length);
            }
        } else {
            compile(*loaded, options, signatures, what);
        }
        return std::make_unique<LiteRtSession>(loaded, std::make_shared<LiteRtSession::Signatures>(std::move(signatures)), 0);
    }

private:
    // Opens the model, again if it was open. `lengths` must last until it is compiled.
    void start(Loaded & loaded, const void * data, size_t size, const LiteRtMagicNumberConfigs * lengths, const std::string & what) const {
        if (loaded.model) api_->DestroyModel(loaded.model);
        if (loaded.environment) api_->DestroyEnvironment(loaded.environment);
        loaded.model       = nullptr;
        loaded.environment = nullptr;
        std::vector<LiteRtEnvOption> environment;
        if (!directory_.empty()) {
            LiteRtEnvOption option{};
            option.value.type      = kLiteRtAnyTypeString;
            option.value.str_value = directory_.c_str();
            for (const auto tag : { kLiteRtEnvOptionTagRuntimeLibraryDir, kLiteRtEnvOptionTagDispatchLibraryDir }) {
                option.tag = tag;
                environment.push_back(option);
            }
        }
        {
            constexpr int   kWarning = 2;
            LiteRtEnvOption option{};
            option.tag             = kLiteRtEnvOptionTagMinLoggerSeverity;
            option.value.type      = kLiteRtAnyTypeInt;
            option.value.int_value = kWarning;
            environment.push_back(option);
        }
        if (lengths) {
            LiteRtEnvOption option{};
            option.tag             = kLiteRtEnvOptionTagMagicNumberConfigs;
            option.value.type      = kLiteRtAnyTypeVoidPtr;
            option.value.ptr_value = lengths;
            environment.push_back(option);
        }
        check(api_->CreateEnvironment(static_cast<int>(environment.size()), environment.data(), &loaded.environment), "cannot start LiteRT");
        check(api_->CreateModelFromBuffer(loaded.environment, data, size, &loaded.model), what.c_str());
    }

    void describe(const Loaded & loaded, LiteRtSession::Signatures & signatures, const std::string & what) const {
        signatures.clear();
        LiteRtParamIndex count = 0;
        check(api_->GetNumModelSignatures(loaded.model, &count), what.c_str());
        for (LiteRtParamIndex i = 0; i < count; ++i) signatures.push_back(describe(loaded.model, i));
        if (signatures.empty()) throw Error(what + ": it has no signature");
    }

    static constexpr int64_t kFirstLength = 512; // of a cache that grows

    // LiteRT-LM files that leave the length of the cache open have a prime number in its place; 0 when there is none.
    static int64_t open_length(const LiteRtSession::Signatures & signatures) {
        for (const auto & s : signatures) {
            if (s->name != "decode") continue;
            for (const auto & in : s->inputs) {
                if (in.name.find("mask") == std::string::npos || in.shape.empty()) continue;
                const int64_t n = in.shape.back();
                bool prime      = n > 10;
                for (int64_t d = 2; prime && d * d <= n; ++d) prime = n % d != 0;
                // Not one that only is prime, such as 640 tokens and that of the step
                const bool cache = std::any_of(s->inputs.begin(), s->inputs.end(), [&](const ValueInfo & c) { return starts_with(c.name, "kv_cache_") && std::count(c.shape.begin(), c.shape.end(), n); });
                if (prime && cache) return n;
            }
        }
        return 0;
    }

    static FileRegion weights_of(const ModelSource & source, const std::string & file, const std::string & weights) {
        const size_t slash = file.rfind('/');
        auto         blob  = source.find(slash == std::string::npos ? weights : file.substr(0, slash + 1) + weights);
        if (!blob) blob = source.find(file + "_weights"); // as open_litertlm() calls them
        if (!blob) throw Error("the model has no file '" + weights + "', which has the weights of '" + file + "'");
        const auto region = blob->region();
        if (!region) throw Error("weights apart from the graph must be in a file");
        return *region;
    }

    using Settings = std::map<std::string, std::string>;

    // Settings of one part of the runtime, which it takes as TOML.
    void add_settings(LiteRtOptions options, const char * part, const Settings & settings, const std::string & what) const {
        std::string text;
        for (const auto & [key, value] : settings) {
            const bool plain = value == "true" || value == "false" || (!value.empty() && (value[0] == '[' || value.find_first_not_of("0123456789") == std::string::npos));
            text += key + " = " + (plain ? value : "\"" + value + "\"") + "\n";
        }
        char * const payload = new char[text.size() + 1];
        std::memcpy(payload, text.c_str(), text.size() + 1);
        const auto          destroy = [](void * p) { delete[] static_cast<char *>(p); };
        LiteRtOpaqueOptions opaque  = nullptr;
        if (const auto status = api_->CreateOpaqueOptions(part, payload, destroy, &opaque); status != kLiteRtStatusOk) {
            destroy(payload);
            check(status, what.c_str());
        }
        if (const auto status = api_->AddOpaqueOptions(options, opaque); status != kLiteRtStatusOk) {
            api_->DestroyOpaqueOptions(opaque);
            check(status, what.c_str());
        }
    }

    // What the GPU needs to know to run a decoder, as LiteRT-LM sets it: it writes the cache in place, so that must be memory
    // that it does not arrange in a way of its own.
    static Settings gpu_defaults(const LiteRtSession::Signatures & signatures) {
        bool cache = false, range = false;
        for (const auto & s : signatures) {
            for (const auto & in : s->inputs) {
                cache |= starts_with(in.name, "kv_cache_");
                range |= in.name == "param_tensor"; // which part of the cache to write and to read
            }
        }
        if (!cache) return {};
        return {
            { "enable_infinite_float_capping", "true" }, // for the mask
            { "external_tensors_mode", "false" },
            { "external_tensor_patterns", R"(["kv_cache_", "param_tensor"])" },
            { "buffer_storage_tensor_patterns", range ? R"(["kv_cache_", "param_tensor"])" : R"(["kv_cache_c_", "kv_cache_r_"])" },
            { "allow_src_quantized_fc_conv_ops", "true" }, // weights of 4 bits in blocks
            { "prefer_texture_weights", "true" },
            { "enable_constant_tensors_sharing", "true" }, // between the signatures
            { "hint_fully_delegated_to_single_delegate", "true" },
        };
    }

    void compile(Loaded & loaded, const SessionOptions & options, const LiteRtSession::Signatures & signatures, const std::string & what) const {
        check(api_->CreateOptions(&loaded.options), what.c_str());
        LiteRtHwAcceleratorSet accelerators = kLiteRtHwAcceleratorCpu;
        for (const auto & provider : options.providers) {
            if (provider.name == "GPU") {
                accelerators |= kLiteRtHwAcceleratorGpu;
                Settings settings = provider.options;
                settings.merge(gpu_defaults(signatures));
                if (!settings.empty()) add_settings(loaded.options, "gpu_options", settings, what);
            } else if (provider.name == "NPU") {
                accelerators |= kLiteRtHwAcceleratorNpu;
                if (!provider.options.empty()) add_settings(loaded.options, "google_tensor", provider.options, what);
            } else if (provider.name != "CPU") {
                throw Error("LiteRT has no provider '" + provider.name + "', only CPU, GPU and NPU");
            }
        }
        loaded.only_cpu = accelerators == kLiteRtHwAcceleratorCpu;
        check(api_->SetOptionsHardwareAccelerators(loaded.options, accelerators), what.c_str());

        // The default of the runtime is one thread. More than there are fast cores only makes it slower.
        Settings  cpu     = options.config;
        const int threads = options.intra_op_threads > 0 ? options.intra_op_threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2));
        cpu.emplace("num_threads", std::to_string(threads));
#ifdef __linux__ // and Android
        cpu.emplace("weight_cache_file_path", ":memory"); // else each signature has packed weights of its own
#endif
        add_settings(loaded.options, "xnnpack", cpu, what);
        // The runtime would load it, and only fail to run it.
        if (loaded.for_npu && !(accelerators & kLiteRtHwAcceleratorNpu)) throw Error(what + ": it is compiled for an NPU, and needs the provider NPU");
        check(api_->CreateCompiledModel(loaded.environment, loaded.model, loaded.options, &loaded.compiled), what.c_str());
        check(api_->SetCompiledModelCancellationFunction(loaded.compiled, &loaded, [](void * data) { return static_cast<const Loaded *>(data)->stop.requested(); }), what.c_str());
        // The runtime uses the CPU without a word for what an accelerator cannot do, which can be all of it.
        for (const auto & [kind, name] : { std::pair(kLiteRtHwAcceleratorGpu, "GPU"), std::pair(kLiteRtHwAcceleratorNpu, "NPU") }) {
            if ((accelerators & kind) && !has_part(loaded.compiled, kind)) {
                throw Error(what + ": nothing of it can run on the " + name + ". The library of LiteRT for it may be missing, or the model or the device is not supported");
            }
        }
    }

    // Whether an accelerator of this kind runs any operator of the model.
    bool has_part(LiteRtCompiledModel compiled, LiteRtHwAcceleratorSet kind) const {
        constexpr char               kWhat[] = "cannot tell what runs the model";
        LiteRtDelegationMetricsConst metrics = nullptr;
        LiteRtParamIndex             count   = 0;
        check(api_->CompiledModelGetDelegationMetrics(compiled, &metrics), kWhat);
        check(api_->GetNumDelegationMetricsAccelerators(metrics, &count), kWhat);
        for (LiteRtParamIndex i = 0; i < count; ++i) {
            LiteRtAcceleratorDelegationMetricsConst part     = nullptr;
            LiteRtHwAcceleratorSet                  hardware = 0;
            int                                     nodes    = 0;
            check(api_->GetDelegationMetricsAccelerator(metrics, i, &part), kWhat);
            check(api_->GetAcceleratorDelegationMetricsHardwareType(part, &hardware), kWhat);
            check(api_->GetAcceleratorDelegationMetricsDelegatedNodeCount(part, &nodes), kWhat);
            if ((hardware & kind) && nodes > 0) return true;
        }
        return false;
    }

    ValueInfo describe(const char * name, LiteRtTensor tensor) const {
        ValueInfo out;
        out.name                = name;
        LiteRtTensorTypeId kind = kLiteRtUnrankedTensorType;
        check(api_->GetTensorTypeId(tensor, &kind), "cannot read a graph");
        if (kind != kLiteRtRankedTensorType) return out;
        LiteRtRankedTensorType type{};
        check(api_->GetRankedTensorType(tensor, &type), "cannot read a graph");
        for (const auto & t : kTypes) {
            if (t.litert == type.element_type) out.dtype = t.dtype;
        }
        out.shape = shape_of(type.layout);
        for (auto & d : out.shape) d = std::max<int64_t>(d, -1);
        LiteRtQuantizationTypeId quantized = kLiteRtQuantizationNone;
        check(api_->GetQuantizationTypeId(tensor, &quantized), "cannot read a graph");
        if (quantized == kLiteRtQuantizationPerTensor) {
            LiteRtQuantizationPerTensor q{};
            check(api_->GetPerTensorQuantization(tensor, &q), "cannot read a graph");
            out.quantization = Quantization{ q.scale, static_cast<float>(q.zero_point) };
        }
        return out;
    }

    std::shared_ptr<Signature> describe(LiteRtModel model, LiteRtParamIndex index) const {
        constexpr char  kWhat[]   = "cannot read a graph";
        auto            out       = std::make_shared<Signature>();
        LiteRtSignature signature = nullptr;
        const char *    name      = nullptr;
        out->index                = index;
        check(api_->GetModelSignature(model, index, &signature), kWhat);
        check(api_->GetSignatureKey(signature, &name), kWhat);
        out->name              = name;
        LiteRtParamIndex count = 0;
        LiteRtTensor     tensor = nullptr;
        check(api_->GetNumSignatureInputs(signature, &count), kWhat);
        for (LiteRtParamIndex i = 0; i < count; ++i) {
            check(api_->GetSignatureInputName(signature, i, &name), kWhat);
            check(api_->GetSignatureInputTensorByIndex(signature, i, &tensor), kWhat);
            out->inputs.push_back(describe(name, tensor));
            out->now.push_back(out->inputs.back().shape);
        }
        check(api_->GetNumSignatureOutputs(signature, &count), kWhat);
        for (LiteRtParamIndex i = 0; i < count; ++i) {
            check(api_->GetSignatureOutputName(signature, i, &name), kWhat);
            check(api_->GetSignatureOutputTensorByIndex(signature, i, &tensor), kWhat);
            out->outputs.push_back(describe(name, tensor));
            // A cache of LiteRT-LM, which writes it to where it was, too.
            ValueInfo & o = out->outputs.back();
            for (const auto & in : out->inputs) {
                if (starts_with(o.name, "kv_cache_") && in.name == o.name && in.dtype == o.dtype && in.shape == o.shape) o.in_place = in.name;
            }
        }
        return out;
    }

    std::shared_ptr<const Api> api_;
    std::string                directory_, version_;
};

} // namespace

std::shared_ptr<Backend> make_litert_backend(const fs::path & library) { return std::make_shared<LiteRtBackend>(library); }

} // namespace transformers
