#pragma once

#include <stdexcept>
#include <string>

namespace transformers {

/// Every failure of the C++ API is reported by throwing this type. The C ABI turns it into a status.
class Error : public std::runtime_error {
public:
    explicit Error(const std::string & message) : std::runtime_error(message) {}
};

} // namespace transformers
