#pragma once

#include "transformers/error.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// `expr` must throw transformers::Error with `text` in its message.
#define CHECK_ERROR(expr, text)                                                                        \
    do {                                                                                               \
        std::string got = "no error";                                                                  \
        try {                                                                                          \
            (void) (expr);                                                                             \
        } catch (const transformers::Error & e) {                                                      \
            got = e.what();                                                                            \
        }                                                                                              \
        if (got == "no error" || got.find(text) == std::string::npos) {                                \
            std::fprintf(stderr, "%s:%d: expected '%s', got: %s\n", __FILE__, __LINE__, text, got.c_str()); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

// The data of tied.onnx and untied.onnx: 5000 x 104 numbers between -0.5 and 0.5
inline std::string tied_data() {
    std::string out(5000 * 104 * 4, '\0');
    uint32_t    seed = 7;
    for (size_t i = 0; i < out.size(); i += 4) {
        seed          = seed * 1103515245 + 12345;
        const float x = static_cast<float>(seed >> 16 & 4095) / 4096.0f - 0.5f;
        std::memcpy(&out[i], &x, 4);
    }
    return out;
}

// A new directory, removed at the end.
struct TempDir {
    std::filesystem::path path;
    TempDir() : path(std::filesystem::temp_directory_path() / ("tfcpp-test-" + std::to_string(std::random_device{}()))) {
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};
