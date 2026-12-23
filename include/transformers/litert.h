#pragma once

#include "transformers/backend.h"

namespace transformers {

/// The LiteRT backend runs .tflite files, and those in a .litertlm file. It uses the runtime that the application already has
/// and never links one itself. It needs LiteRT 2.5 or later.
///
/// From a shared library. An empty path uses the platform's usual name, e.g. libLiteRt.so. Accelerators and other libraries of
/// LiteRT are looked for next to it.
///
/// SessionOptions::providers can have "GPU" and "NPU". The options of "GPU" are those of the runtime by the names in its
/// litert_gpu_options.cc, such as { "precision", "2" } for 32 bits instead of 16, or serialization_dir to load faster the next time.
/// Loading fails if nothing of the model can run on the chosen hardware. SessionOptions::config has those of the CPU, in
/// litert_cpu_options.cc, such as weight_cache_file_path.
std::shared_ptr<Backend> make_litert_backend(const std::filesystem::path & library = {});

} // namespace transformers
