#pragma once

#include "transformers/source.h"

#include <functional>
#include <string>
#include <vector>

// LiteRT models whose weights are in other files
namespace transformers::tflite {

// Names of the files that have weights of the model
std::vector<std::string> weight_files(const Blob & model);

// The same model, but the weights of each file are at another place: `place` gives the file on disk, and where in it the
// weights begin. The runtime maps them from there. This way it needs no function of the runtime for it: those that take
// weights from the application are not part of its stable interface.
std::string place_weights(const Blob & model, const std::function<FileRegion(const std::string & file)> & place);

} // namespace transformers::tflite
