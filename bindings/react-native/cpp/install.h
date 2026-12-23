#pragma once

#include <ReactCommon/CallInvoker.h>
#include <jsi/jsi.h>

namespace transformers::react_native {

/// Puts the functions of index.js at `global.__transformersCpp`. `ort_api_base` is what OrtGetApiBase() returns when ONNX Runtime is
/// linked into the app, or null when it is a library.
void install(facebook::jsi::Runtime & runtime, std::shared_ptr<facebook::react::CallInvoker> invoker, const void * ort_api_base);

} // namespace transformers::react_native
