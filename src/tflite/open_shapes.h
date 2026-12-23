#pragma once

#include <string>

namespace transformers::tflite {

// Gives each dimension that the model leaves open the size that is written in it, which is 1. For runtimes that cannot change it.
void close_shapes(std::string & model);

} // namespace transformers::tflite
