#pragma once

#include "transformers/backend.h"

#include <map>
#include <string>

// What a graph says about how its numbers are quantized
namespace transformers::onnx {

// What the whole numbers mean that the graph takes and returns, by the name of the input or output. An input goes to a
// DequantizeLinear, and an output comes from a QuantizeLinear, with one scale for the whole tensor.
std::map<std::string, Quantization> quantizations(const Blob & model);

// Whether the graph has dynamic quantization, also inside of others: Session::same_in_parts() is false then.
bool rounds_by_range(const Blob & model);

} // namespace transformers::onnx
