#pragma once

#include <cstdint>
#include <string>

namespace transformers::tflite {

// Lets a runtime change the dimensions of `length` in the inputs of a model, by leaving that dimension out of the shapes of its
// RESHAPE operators. False, without a change, when something else in it depends on the length.
bool free_length(std::string & model, int64_t length);

} // namespace transformers::tflite
