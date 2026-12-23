#pragma once

#include "nlohmann/json.hpp"

#include <stdexcept>
#include <string>

namespace transformers::serve {

using Json = nlohmann::ordered_json;

// What a client gets as {"error": {...}}, with an HTTP status.
class ApiError : public std::runtime_error {
public:
    ApiError(int status, const std::string & message, std::string code = {}) : std::runtime_error(message), status(status), code(std::move(code)) {}

    int         status;
    std::string code;

    Json json() const {
        return { { "error", { { "message", what() }, { "type", status < 500 ? "invalid_request_error" : "server_error" }, { "param", nullptr }, { "code", code.empty() ? Json() : Json(code) } } } };
    }
};

} // namespace transformers::serve
