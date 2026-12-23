#pragma once

#include "backend/web/js_objects.h"
#include "backend/web/web_backend.h"
#include "nlohmann/json.hpp"
#include "transformers/error.h"

#include <emscripten.h>

#include <cstring>
#include <map>
#include <string>

extern std::string g_error; // of the last call, for tfcpp_error()

// Null or 0 when `f` throws
template <typename F> auto guarded(F && f) -> decltype(f()) {
    try {
        g_error.clear();
        return f();
    } catch (const std::exception & e) {
        g_error = e.what();
        return {};
    }
}

// { "providers": [{ "name", "options" }], "config": { ... } }
inline transformers::SessionOptions session_options(const nlohmann::json & o) {
    transformers::SessionOptions out;
    for (const auto & p : o.value("providers", nlohmann::json::array())) {
        out.providers.push_back({ p.at("name"), p.value("options", std::map<std::string, std::string>()) });
    }
    out.config = o.value("config", std::map<std::string, std::string>());
    return out;
}
