#pragma once

#include "nlohmann/json.hpp"

#include <initializer_list>
#include <string>
#include <utility>

namespace transformers {

// "image", "audio" or "video" for a part of a message that has one; empty for others, such as text
template <class Json> std::string media_of(const Json & part) {
    if (!part.is_object()) return "";
    const auto type = part.find("type");
    for (const auto & [key, media] : std::initializer_list<std::pair<const char *, const char *>>{
             { "image", "image" }, { "image_url", "image" }, { "input_image", "image" }, { "audio", "audio" }, { "audio_url", "audio" }, { "input_audio", "audio" }, { "video", "video" }, { "video_url", "video" } }) {
        if (type != part.end() ? *type == key : part.contains(key)) return media;
    }
    return "";
}

} // namespace transformers
