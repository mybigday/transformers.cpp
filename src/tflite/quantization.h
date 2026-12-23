#pragma once

#include "transformers/backend.h"

#include <map>
#include <string>

namespace transformers::tflite {

// What the whole numbers of the inputs and outputs mean, by the name of the tensor and by that in each signature
std::map<std::string, Quantization> quantizations(const Blob & model);

} // namespace transformers::tflite
