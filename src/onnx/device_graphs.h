#pragma once

#include "transformers/backend.h"

#include <string>

// Models of one operator, for work on tensors that are in the memory of a provider. Input "x", output "y".
namespace transformers::onnx {

std::string copy_graph(DType dtype);

// Takes "places" (int32, a list) along `axis`.
std::string gather_graph(DType dtype, size_t axis);

} // namespace transformers::onnx
