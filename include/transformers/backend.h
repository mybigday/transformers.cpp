#pragma once

#include "transformers/source.h"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace transformers {

/// Numbered as onnx.TensorProto.DataType.
enum class DType : int32_t {
    undefined = 0,
    f32       = 1,
    u8        = 2,
    i8        = 3,
    u16       = 4,
    i16       = 5,
    i32       = 6,
    i64       = 7,
    string    = 8,
    boolean   = 9,
    f16       = 10,
    f64       = 11,
    u32       = 12,
    u64       = 13,
    bf16      = 16,
};

size_t       dtype_size(DType dtype); ///< bytes per element; throws for types without a fixed size
const char * dtype_name(DType dtype);

using Shape = std::vector<int64_t>;

/// Number of elements; throws on a negative dimension or overflow.
size_t element_count(const Shape & shape);

/// A dense tensor in CPU memory. Copies share the storage.
class Tensor {
public:
    Tensor() = default;
    Tensor(DType dtype, Shape shape);                                               ///< zero-filled
    Tensor(DType dtype, Shape shape, void * data, std::shared_ptr<void> owner);     ///< wraps memory

    /// For memory that is about to be written: large tensors take no time and no pages until then.
    static Tensor uninitialized(DType dtype, Shape shape);

    template <typename T> static Tensor from(DType dtype, Shape shape, const std::vector<T> & values) {
        Tensor t(dtype, std::move(shape));
        t.assign(values.data(), values.size() * sizeof(T));
        return t;
    }

    DType         dtype() const { return dtype_; }
    const Shape & shape() const { return shape_; }
    size_t        count() const { return element_count(shape_); }
    size_t        bytes() const { return count() * dtype_size(dtype_); }

    void *       data() { return data_; }
    const void * data() const { return data_; }

    template <typename T> const T * as() const { return static_cast<const T *>(data_); }
    template <typename T> T *       as() { return static_cast<T *>(data_); }

private:
    void assign(const void * src, size_t n);

    DType                 dtype_ = DType::undefined;
    Shape                 shape_;
    void *                data_ = nullptr;
    std::shared_ptr<void> owner_;
};

/// A tensor held by a runtime, possibly in device memory. Feed it back without going through the CPU.
class Value {
public:
    virtual ~Value()                     = default;
    virtual DType  dtype() const         = 0;
    virtual Shape  shape() const         = 0;
    virtual Tensor to_cpu() const        = 0; ///< shares memory with the value when that is on the CPU, and is a copy otherwise
    virtual bool   on_cpu() const { return true; }

    /// What the runtime uses to refer to device memory, for applications that go on with it there: with ONNX Runtime a pointer for
    /// CUDA, and a WGPUBuffer for WebGPU. Null for a tensor on the CPU, and where the runtime does not tell. Valid as long as the value.
    virtual void * device_memory() const { return nullptr; }
};

using ValuePtr = std::shared_ptr<const Value>;
using ValueMap = std::map<std::string, ValuePtr>;

ValuePtr make_value(Tensor tensor);

/// What the whole numbers of a tensor mean: real = (stored - zero_point) * scale.
struct Quantization {
    float scale      = 1;
    float zero_point = 0;

    bool operator==(const Quantization & other) const { return scale == other.scale && zero_point == other.zero_point; }
    bool operator!=(const Quantization & other) const { return !(*this == other); }
};

struct ValueInfo {
    std::string name;
    DType       dtype = DType::undefined;
    Shape       shape; ///< -1 for a dynamic dimension

    /// Set when the graph takes or returns whole numbers that stand for real ones, as those for NPUs often do.
    std::optional<Quantization> quantization;

    /// The name of each dimension that has one, such as "batch_size"; otherwise empty.
    std::vector<std::string> dimensions;

    /// Of an output: the input that it continues, when both can be the same memory. This is a key/value
    /// cache [batch, heads, length, size] whose length may be more than what is in use, so that a run
    /// only adds to it.
    std::string in_place;

    /// With in_place: only the part in use is read, and it begins at 0. So the rest need not be zeros, and
    /// there can be no padding on the left, except when the attention mask is all that says what to read.
    bool in_place_partial = false, in_place_masked = false;

    /// With in_place: the lengths that the cache can have, from short to long. It can change between runs, and all inputs that have
    /// a dimension for it, such as the mask, change with it. A run takes longer with a longer one. Empty: any length.
    std::vector<size_t> in_place_lengths;
};

struct ExecutionProvider {
    std::string                        name; ///< e.g. "XNNPACK", "CoreML", "QNN"; empty options are fine
    std::map<std::string, std::string> options;
};

struct SessionOptions {
    std::vector<ExecutionProvider>     providers; ///< in order of preference; the CPU always comes last
    int                                intra_op_threads = 0; ///< 0: the runtime decides
    std::map<std::string, std::string> config;               ///< passed to the runtime as is

    /// An output [batch, length, size] of which only the last position is needed, such as the logits of a
    /// decoder. When the graph allows it, only that is computed, and the shape in outputs() has length 1.
    std::string last_position_of;

    /// How exact products with weights of 4 or 8 bits are, where the graph does not say it. It is `accuracy_level` of the
    /// operator MatMulNBits. With 4 the other side is rounded to 8 bits in blocks, as llama.cpp does, which is much faster on ARM.
    /// With 0 it stays as it is: a little more exact, the same as transformers.js, and with less memory.
    int accuracy_level = 4;

    /// How many tokens the cache of a decoder has room for, when the file leaves that open until it is loaded. This memory is all
    /// used from the start, except on the CPU when the graph allows it to grow. Only some files of LiteRT are like this.
    size_t cache_length = 4096;

    /// Replace parts of the graph by operators of the runtime that do the same faster, where all `providers` have these.
    /// False keeps the graph as it is, for comparisons.
    bool fuse_operators = true;

    /// A directory for what a provider has compiled before and wants to open as a file, as QNN does. When the model is a GTUF file,
    /// it is written there once, and stays there. Without a directory it is loaded from memory, which takes several times its size.
    std::filesystem::path context_dir;
};

enum class Place { cpu, device }; ///< device: where the runtime makes the output, which can be the CPU too

/// A run that is repeated, for loops that feed outputs back. What is bound stays bound until it is
/// replaced, and nothing is copied that is in the right memory already.
class Binding {
public:
    virtual ~Binding() = default;

    virtual void input(const std::string & name, ValuePtr value) = 0;

    /// Outputs that are not bound are not returned. `memory` must have the shape that the output will
    /// have; it may be an input too, but only as ValueInfo::in_place says. With a Place, each run makes
    /// a new value.
    virtual void output(const std::string & name, ValuePtr memory) = 0;
    virtual void output(const std::string & name, Place place)     = 0;
    virtual void drop_output(const std::string & name)             = 0; ///< it is not needed from now on

    virtual void     run()                                = 0;
    virtual ValuePtr value(const std::string & name) const = 0; ///< an output of the last run
};

class Session {
public:
    virtual ~Session() = default;

    virtual const std::vector<ValueInfo> & inputs() const  = 0;
    virtual const std::vector<ValueInfo> & outputs() const = 0;
    const ValueInfo & input_info(const std::string & name) const; ///< throws when there is none

    /// Whether a text can run in parts with the same result. Graphs with dynamic quantization round by the range of all numbers in a
    /// run, so theirs is another one.
    virtual bool same_in_parts() const { return true; }

    /// Some files have more than one way to run the same weights, each with inputs and outputs of its own, such as "prefill_128"
    /// and "decode". These are their names, and the session of one of them, which shares the weights. This session is the first.
    virtual std::vector<std::string> signatures() const { return {}; }
    virtual std::shared_ptr<Session> signature(const std::string & name);

    /// Runs the graph. `wanted` limits the outputs that are computed; empty means all.
    virtual ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted = {}) = 0;

    /// The session must outlive the binding. This one is made of run(), for backends without a better way.
    virtual std::unique_ptr<Binding> bind();

    /// Memory for the input `name`, on the device that reads it. The contents are not defined.
    virtual ValuePtr allocate(const std::string & name, const Shape & shape);

    /// Takes memory of the application as a value, without a copy: it has to be where the runtime reads the input `name`, and be as
    /// Value::device_memory() says when that is a device. `owner` is kept as long as the value. Throws when the backend cannot do it.
    virtual ValuePtr wrap(const std::string & name, const Shape & shape, void * memory, std::shared_ptr<void> owner = nullptr);

    /// The parts of a tensor at `places` along `axis`, made on the device that has the tensor. With `to`, which allocate() returned,
    /// they are written there. Null when the tensor is on the CPU, or the backend cannot do it: then to_cpu() is the way.
    virtual ValuePtr gather(const ValuePtr & from, size_t axis, const std::vector<int64_t> & places, const ValuePtr & to = nullptr);

    /// Calls `change` with the contents of memory that allocate() returned, which it can read and write. False when that is not possible.
    virtual bool edit(const ValuePtr & memory, const std::function<void(void * data)> & change);
};

class Backend {
public:
    virtual ~Backend()                                       = default;
    virtual std::string              name() const            = 0;
    virtual std::string              version() const         = 0;
    virtual std::string              graph_extension() const { return ".onnx"; } ///< of the files that it loads
    /// Loads the graph `file` of `source`. The session keeps what it needs of the source alive.
    virtual std::unique_ptr<Session> load(const ModelSource & source, const std::string & file,
                                          const SessionOptions & options = {}) = 0;

    /// Loads a library with an execution provider, which SessionOptions::providers can then name. For the whole process; again with the
    /// same library does nothing.
    virtual void register_provider(const std::string & name, const std::filesystem::path & library);
};

} // namespace transformers
