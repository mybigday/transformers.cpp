#pragma once

#include "transformers/source.h"

#include <string>
#include <vector>

namespace transformers::tflite {

// The operators of the model that do not belong to LiteRT itself, such as "DISPATCH_OP"
std::vector<std::string> custom_operators(const Blob & model);

// Throws when one of these is of TensorFlow, which LiteRT does not have. `what` begins the message.
void refuse_tensorflow(const std::vector<std::string> & operators, const std::string & what);

} // namespace transformers::tflite
