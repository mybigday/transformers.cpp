#pragma once

#include "transformers/backend.h"

// See also to_float(), from_float() and to_integers() in transformers/model.h, which are in tensor_conversion.cpp.
namespace transformers {

// A part of `from` that begins at an element, with another shape. Shares the memory, and keeps it alive.
Tensor view(const Tensor & from, Shape shape, size_t begin = 0);

} // namespace transformers
