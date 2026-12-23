#pragma once

#include "transformers/source.h"

namespace transformers {

// A file in `directory` with the bytes of `blob`, for libraries that open files by name only. Its name is made of the content, so
// it is written once, also when several models have the same file. One that is not complete is written again.
std::filesystem::path extract_to(const std::filesystem::path & directory, const Blob & blob, const std::string & extension);

} // namespace transformers
