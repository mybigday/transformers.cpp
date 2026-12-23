#pragma once

#include "transformers/backend.h"

#include <set>

namespace transformers {

// The formats of the model files, by their extensions: "onnx", "tflite".
std::set<std::string> formats_of(const std::vector<FileEntry> & files);

// Throws when the model has graphs, but none in the format that the backend loads. For places that found no graph: it is the reason then.
void check_formats(const ModelSource & source, const Backend & backend);

} // namespace transformers
