#pragma once

#include "nlohmann/json.hpp"
#include "transformers/backend.h"

#include <functional>
#include <map>
#include <memory>
#include <string>

// The Web side of the library. Files and tensors live in JavaScript, and C++ holds their numeric
// ids in `Module.tfcpp` (set up by bindings/web/transformers.mjs).
//
// Reading a file and running a session suspend the WebAssembly stack, so an exported function that
// does either is asynchronous for its caller, and only one may be in progress at a time.
namespace transformers::web {

// Takes a string from JavaScript; throws when it reports an error.
std::string take(char * text, const std::string & what);

// Owns the id of a JavaScript object.
class Handle {
public:
    explicit Handle(int id) : id_(id) {}
    ~Handle();
    Handle(const Handle &)             = delete;
    Handle & operator=(const Handle &) = delete;

    int id() const { return id_; }

private:
    int id_;
};

// Takes over the id of a JavaScript file object.
BlobPtr make_blob(int id, uint64_t size);

// The id of the JavaScript file of a blob, which keeps it. Throws when it is not one.
int file_id(const Blob & blob);

// Takes over the id of a JavaScript tensor. `on_device`: it is in a GPUBuffer or MLTensor, which belongs to `session`.
ValuePtr make_value(int id, DType dtype, Shape shape, bool on_device = false, std::shared_ptr<const Handle> session = nullptr);

// The id of a value; a CPU tensor is copied to JavaScript first. The caller owns the id.
int release_id(const Value & value);

// Takes over a JavaScript session: { "id", "inputs": [{ "name", "dtype", "shape" }], "outputs" }. `explain` can throw a better
// error after a run that failed. `gather` does Session::gather() for tensors on the GPU.
using Gather = std::function<ValuePtr(const ValuePtr & from, size_t axis, const std::vector<int64_t> & places)>;
std::unique_ptr<Session> make_session(const nlohmann::json & info, const std::map<std::string, Quantization> & quantizations, std::function<void()> explain = {}, Gather gather = {});

nlohmann::json providers_json(const SessionOptions & options);

} // namespace transformers::web
