#pragma once

#include "transformers/source.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

inline void write(const std::filesystem::path & path, const std::string & text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

inline transformers::BlobPtr blob_of(const std::string & bytes) {
    auto owner = std::make_shared<std::string>(bytes);
    return transformers::memory_blob(owner->data(), owner->size(), owner);
}
