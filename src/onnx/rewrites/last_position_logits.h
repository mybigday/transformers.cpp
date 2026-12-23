#pragma once

#include "transformers/source.h"

#include <optional>
#include <string>

namespace transformers::onnx {

// Makes the graph compute `output` [batch, length, size] only for the last position, by cutting the input of
// the matrix multiplication that it comes from. For the logits of a long prompt this saves much time and
// memory. Nothing when the graph has another form. The result is a copy, so the weights should be external.
std::optional<std::string> keep_last_position(const Blob & model, const std::string & output);

} // namespace transformers::onnx
