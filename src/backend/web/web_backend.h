#pragma once

#include "transformers/backend.h"

#include <string>

// Backends that run graphs with a runtime that the page has
namespace transformers::web {

// onnxruntime-web, for .onnx. Where it leaves outputs when the graph runs on WebGPU: "cpu", "gpu-buffer", or "auto" for the GPU
// when they are likely to be the input of the next run, such as a key/value cache.
std::shared_ptr<Backend> make_ort_backend(const std::string & output_location = "auto");
std::shared_ptr<Backend> make_litert_backend(); // LiteRT.js, for .tflite

// The one for graphs with this extension
inline std::shared_ptr<Backend> make_backend(const std::string & extension, const std::string & output_location = "auto") {
    return extension == ".tflite" ? make_litert_backend() : make_ort_backend(output_location);
}

} // namespace transformers::web
