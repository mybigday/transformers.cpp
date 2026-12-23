#pragma once

#include <stdexcept>
#include <string>

// A program that hides its symbols must still be able to catch what the library throws.
#if defined(__GNUC__) && !defined(_WIN32)
#    define TFCPP_THROWN __attribute__((visibility("default")))
#else
#    define TFCPP_THROWN
#endif

namespace transformers {

/// Every failure of the C++ API is reported by throwing this type. The C ABI turns it into a status.
class TFCPP_THROWN Error : public std::runtime_error {
public:
    explicit Error(const std::string & message) : std::runtime_error(message) {}
};

} // namespace transformers
