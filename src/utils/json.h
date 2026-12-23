#pragma once

#include "nlohmann/json.hpp"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>

// Values of configs, in which a key can be absent, null, or of another type. json::value() is only for keys that are
// never null: it throws then.
namespace transformers {

inline std::string string_or(const nlohmann::json & config, const char * key, const char * fallback = "") {
    const auto it = config.find(key);
    return it != config.end() && it->is_string() ? it->get<std::string>() : std::string(fallback);
}

inline bool bool_or(const nlohmann::json & config, const char * key, bool fallback) {
    const auto it = config.find(key);
    return it != config.end() && it->is_boolean() ? it->get<bool>() : fallback;
}

// Of the first key that has a whole number
inline std::optional<int64_t> find_integer(const nlohmann::json & config, std::initializer_list<const char *> keys) {
    for (const char * key : keys) {
        if (const auto it = config.find(key); it != config.end() && it->is_number_integer()) return it->get<int64_t>();
    }
    return std::nullopt;
}

// Null when there is none
inline const nlohmann::json * find_object(const nlohmann::json & config, const char * key) {
    const auto it = config.find(key);
    return it != config.end() && it->is_object() ? &*it : nullptr;
}

} // namespace transformers
