#pragma once

#include <cstdlib>
#include <filesystem>

// The ONNX Runtime to test with: $TFCPP_ORT_LIBRARY, or empty for the one of the system. Only the
// tests read this variable; applications pass a path to make_ort_backend().
inline std::filesystem::path ort_library() {
    const char * path = std::getenv("TFCPP_ORT_LIBRARY");
    return path ? std::filesystem::u8path(path) : std::filesystem::path();
}
