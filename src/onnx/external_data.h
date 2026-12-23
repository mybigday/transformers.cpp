#pragma once

#include "onnx/proto.h"
#include "transformers/source.h"

#include <functional>
#include <optional>
#include <set>
#include <string>

// Edits where an ONNX model finds its weights, on the protobuf wire format, so that a runtime can map
// them in place. Weights themselves are never read, except for tensors that stay inline.
namespace transformers::onnx {

// The external data files that the model refers to, as written in it.
std::set<std::string> external_locations(const Blob & model);

// The name in the repo of the external data `location` of the model `model_file`.
std::string data_name(const std::string & model_file, const std::string & location);

// Appends a range of `blob` to `out`, up to the end when there is no `length`.
void append_range(const Blob & blob, uint64_t offset, std::optional<uint64_t> length, std::string & out);

// Where the data of an external tensor is
struct Place {
    std::string             location;
    uint64_t                offset = 0;
    std::optional<uint64_t> length; // nothing: up to the end of the file
};

// Nothing for a tensor that has its data inside.
std::optional<Place> external_place(Reader & in, const Field & tensor);

// The file that holds some data, as the runtime will be told.
struct Target {
    std::string location;
    uint64_t    offset = 0; // of the data in that file
    uint64_t    size   = 0;
};

struct RewriteOptions {
    // Where the external file `location` is now. Throws when there is no such file.
    std::function<Target(const std::string & location)> external;

    // Instead of `external`: moves each tensor on its own. The result has a length. What ONNX Runtime saved pre-packed is left out.
    std::function<Place(const Place & from)> move;

    // Where the model file itself is. When set, initializers with at least `min_size` bytes of
    // inline raw data become external data that points into the model file.
    std::optional<Target> self;

    // Some ways to load a model find external data only for the initializers of the main graph. When
    // this is set, all other tensors (those of subgraphs and node attributes) are made inline. It
    // appends a range of the external file `location` to `out`; `length` is empty for "to the end".
    std::function<void(const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out)> read_nested;

    // Smaller tensors stay inline: shape inference needs the values of some of them.
    uint64_t min_size = 1024;

    // Raw data that is not at a multiple of this file offset stays inline.
    uint64_t alignment = 1;
};

struct Rewritten {
    std::string model;
    size_t      inline_moved   = 0; // initializers that became external
    size_t      external_moved = 0; // external tensors
};

Rewritten rewrite(const Blob & model, const RewriteOptions & options);

} // namespace transformers::onnx
