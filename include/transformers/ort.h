#pragma once

#include "transformers/backend.h"

struct OrtApiBase;

namespace transformers {

/// @file
/// The ONNX Runtime backend uses the runtime that the application already has and never links one
/// itself. It needs ONNX Runtime 1.31 or later.

/// From a shared library. An empty path uses the platform's usual name, e.g. libonnxruntime.so; a
/// library that the process has already loaded is reused.
std::shared_ptr<Backend> make_ort_backend(const std::filesystem::path & library = {});

/// From an API table, for runtimes that are linked statically: pass OrtGetApiBase().
std::shared_ptr<Backend> make_ort_backend(const OrtApiBase * api_base);

} // namespace transformers
