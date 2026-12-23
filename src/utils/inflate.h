#pragma once

#include <cstddef>
#include <string>

namespace transformers {

// Unpacks zlib data (RFC 1950) that has `size` bytes when unpacked; throws when it does not.
std::string inflate(const void * data, size_t length, size_t size);

} // namespace transformers
