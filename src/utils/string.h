#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

// Helpers for bytes and ASCII; unicode.h has those for characters. src/utils is for what several parts of the library
// need and what belongs to none of them. A helper with one user stays in the file that uses it.
namespace transformers {

inline bool starts_with(std::string_view s, std::string_view head) { return s.substr(0, head.size()) == head; }
inline bool ends_with(std::string_view s, std::string_view tail) { return s.size() >= tail.size() && s.substr(s.size() - tail.size()) == tail; }

inline std::string lowercase_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

// For messages. u8string() is of another type in C++20, which some files are compiled with.
inline std::string utf8(const std::filesystem::path & path) {
    const auto s = path.u8string();
    return std::string(s.begin(), s.end());
}

// Removes `tail` from the end; false when it is not there.
inline bool remove_suffix(std::string & s, std::string_view tail) {
    if (!ends_with(s, tail)) return false;
    s.resize(s.size() - tail.size());
    return true;
}

// Without the spaces, tabs and line breaks at the beginning, or on both sides.
inline std::string trim_left(const std::string & s) {
    const size_t begin = s.find_first_not_of(" \t\n\r");
    return begin == std::string::npos ? std::string() : s.substr(begin);
}
inline std::string trim(const std::string & s) {
    std::string out = trim_left(s);
    out.resize(out.find_last_not_of(" \t\n\r") + 1);
    return out;
}

inline std::string replace_text(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    for (size_t at = 0; (at = s.find(from, at)) != std::string::npos; at += to.size()) s.replace(at, from.size(), to);
    return s;
}

// For messages: "a, b, c"
inline void add_to_list(std::string & list, std::string_view item) {
    if (!list.empty()) list += ", ";
    list += item;
}

// "en" of the token "<|en|>"
inline std::optional<std::string> tag_name(std::string_view token) {
    if (token.size() <= 4 || !starts_with(token, "<|") || !ends_with(token, "|>")) return std::nullopt;
    return std::string(token.substr(2, token.size() - 4));
}

} // namespace transformers
