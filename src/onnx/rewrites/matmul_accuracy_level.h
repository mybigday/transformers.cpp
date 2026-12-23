#pragma once

#include "transformers/source.h"

#include <optional>
#include <string>

namespace transformers::onnx {

// Writes SessionOptions::accuracy_level into the MatMulNBits nodes that have none, also in subgraphs. Nothing when there is no such
// node. The result is a copy, so the weights should be external.
std::optional<std::string> set_accuracy_level(const Blob & model, int level);

} // namespace transformers::onnx
