#pragma once

#include "transformers/backend.h"

// Backends that run graphs with a runtime that the page has
namespace transformers::web {

std::shared_ptr<Backend> make_ort_backend();    // onnxruntime-web, for .onnx
std::shared_ptr<Backend> make_litert_backend(); // LiteRT.js, for .tflite

// The one for graphs with this extension
inline std::shared_ptr<Backend> make_backend(const std::string & extension) { return extension == ".tflite" ? make_litert_backend() : make_ort_backend(); }

} // namespace transformers::web
