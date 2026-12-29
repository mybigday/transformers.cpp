#include "transformers/backend.h"
#include "transformers/error.h"

#include <cstring>

namespace transformers {

size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::u8:
        case DType::i8:
        case DType::boolean: return 1;
        case DType::u16:
        case DType::i16:
        case DType::f16:
        case DType::bf16: return 2;
        case DType::f32:
        case DType::i32:
        case DType::u32: return 4;
        case DType::i64:
        case DType::u64:
        case DType::f64: return 8;
        default: throw Error(std::string("tensor type ") + dtype_name(dtype) + " has no element size");
    }
}

const char * dtype_name(DType dtype) {
    switch (dtype) {
        case DType::f32: return "float32";
        case DType::u8: return "uint8";
        case DType::i8: return "int8";
        case DType::u16: return "uint16";
        case DType::i16: return "int16";
        case DType::i32: return "int32";
        case DType::i64: return "int64";
        case DType::string: return "string";
        case DType::boolean: return "bool";
        case DType::f16: return "float16";
        case DType::f64: return "float64";
        case DType::u32: return "uint32";
        case DType::u64: return "uint64";
        case DType::bf16: return "bfloat16";
        default: return "undefined";
    }
}

size_t element_count(const Shape & shape) {
    size_t n = 1;
    for (const int64_t d : shape) {
        if (d < 0) throw Error("tensor shape has a negative dimension");
        if (d != 0 && n > SIZE_MAX / 16 / static_cast<uint64_t>(d)) throw Error("tensor shape is too large");
        n *= static_cast<size_t>(d);
    }
    return n;
}

Tensor::Tensor(DType dtype, Shape shape) : dtype_(dtype), shape_(std::move(shape)) {
    // 64-bit words, so that any element type is aligned.
    std::shared_ptr<uint64_t[]> storage(new uint64_t[bytes() / 8 + 1]());
    data_  = storage.get();
    owner_ = std::shared_ptr<void>(storage, data_);
}

Tensor Tensor::uninitialized(DType dtype, Shape shape) {
    Tensor t;
    t.dtype_ = dtype;
    t.shape_ = std::move(shape);
    std::shared_ptr<uint64_t[]> storage(new uint64_t[t.bytes() / 8 + 1]);
    t.data_  = storage.get();
    t.owner_ = std::shared_ptr<void>(storage, t.data_);
    return t;
}

Tensor::Tensor(DType dtype, Shape shape, void * data, std::shared_ptr<void> owner)
    : dtype_(dtype), shape_(std::move(shape)), data_(data), owner_(std::move(owner)) {}

void Tensor::assign(const void * src, size_t n) {
    if (n != bytes()) {
        throw Error("tensor needs " + std::to_string(bytes()) + " bytes of data, got " + std::to_string(n));
    }
    if (n) std::memcpy(data_, src, n);
}

namespace {

class TensorValue final : public Value {
public:
    explicit TensorValue(Tensor tensor) : tensor_(std::move(tensor)) {}

    DType  dtype() const override { return tensor_.dtype(); }
    Shape  shape() const override { return tensor_.shape(); }
    Tensor to_cpu() const override { return tensor_; }

private:
    Tensor tensor_;
};

class RunBinding final : public Binding {
public:
    explicit RunBinding(Session & session) : session_(session) {}

    void input(const std::string & name, ValuePtr value) override { inputs_[name] = std::move(value); }
    void output(const std::string & name, ValuePtr memory) override { outputs_[name] = std::move(memory); }
    void output(const std::string & name, Place) override { outputs_[name] = nullptr; }
    void drop_output(const std::string & name) override { outputs_.erase(name); }

    void run() override {
        std::vector<std::string> wanted;
        for (const auto & [name, memory] : outputs_) wanted.push_back(name);
        values_ = session_.run(inputs_, wanted);
        for (const auto & [name, memory] : outputs_) {
            if (!memory) continue;
            const Tensor from = values_.at(name)->to_cpu();
            Tensor       to   = memory->to_cpu();
            if (from.dtype() != to.dtype() || from.shape() != to.shape()) throw Error("the output '" + name + "' does not fit the memory that is bound to it");
            if (from.data() != to.data() && from.bytes()) std::memcpy(to.data(), from.data(), from.bytes());
            values_[name] = memory;
        }
    }
    ValuePtr value(const std::string & name) const override {
        const auto it = values_.find(name);
        if (it == values_.end()) throw Error("the output '" + name + "' is not bound");
        return it->second;
    }

private:
    Session & session_;
    ValueMap  inputs_, outputs_, values_;
};

} // namespace

void Backend::register_provider(const std::string &, const std::filesystem::path &) { throw Error("this runtime does not load execution providers"); }

std::unique_ptr<Binding> Session::bind() { return std::make_unique<RunBinding>(*this); }

ValuePtr Session::allocate(const std::string & name, const Shape & shape) { return make_value(Tensor::uninitialized(input_info(name).dtype, shape)); }

ValuePtr Session::wrap(const std::string &, const Shape &, void *, std::shared_ptr<void>) { throw Error("this backend cannot take memory of the application"); }

ValuePtr Session::gather(const ValuePtr &, size_t, const std::vector<int64_t> &, const ValuePtr &) { return nullptr; }

bool Session::edit(const ValuePtr & memory, const std::function<void(void *)> & change) {
    if (!memory->on_cpu()) return false;
    change(memory->to_cpu().data());
    return true;
}

std::shared_ptr<Session> Session::signature(const std::string & name) { throw Error("the graph has no signature '" + name + "'"); }

const ValueInfo & Session::input_info(const std::string & name) const {
    for (const auto & info : inputs()) {
        if (info.name == name) return info;
    }
    throw Error("the graph has no input '" + name + "'");
}

ValuePtr make_value(Tensor tensor) {
    return std::make_shared<TensorValue>(std::move(tensor));
}

} // namespace transformers
