#pragma once

#include "transformers/source.h"

#include <functional>
#include <optional>
#include <string>

namespace transformers::onnx {

// The product that makes the output `logits`, when it is still of float weights in a graph with others of 4 or 8 bits
// (MatMulNBits): rounds them to 8 bits, and takes the token embeddings from the same ones when these were the same before. All
// large weights must be external: `read` appends a part of the file `location` to `out`. The new ones are appended to `data`,
// which the graph calls `file`. Nothing when there is nothing to change.
using ReadData = std::function<void(const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out)>;
std::optional<std::string> quantize_head(const Blob & model, const ReadData & read, const std::string & file, std::string & data);

} // namespace transformers::onnx
