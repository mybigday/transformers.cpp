#include "transformers/conversation.h"

#include "pipeline/common/message_media.h"
#include "transformers/error.h"

#include <iterator>

namespace transformers {

namespace {

template <class T> void move_to(std::vector<T> & to, std::vector<T> & from) { to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end())); }

// Templates need not see where the image or audio is from, but can read other fields, such as the languages of TranslateGemma.
template <class Json> Json without_source(const Json & part, const std::string & media) {
    Json out{ { "type", media } };
    for (const auto & [key, value] : part.items()) {
        const bool source = key == media || key == media + "_url" || key == "input_" + media || key == "url" || key == "path" || key == "base64" || key == "data";
        if (key != "type" && !source) out[key] = value;
    }
    return out;
}

} // namespace

void Conversation::clear() {
    messages_ = Json::array();
    images_.clear();
    audios_.clear();
}

Conversation & Conversation::tool(const std::string & name, Content content, const std::string & id) {
    Json message{ { "name", name } };
    if (!id.empty()) message["tool_call_id"] = id;
    return add("tool", std::move(content), std::move(message));
}

Conversation & Conversation::add(const char * role, Content content, Json message) {
    Json out{ { "role", role } };
    out.update(message);
    std::vector<Image> images;
    std::vector<Audio> audios;
    if (content.parts.size() == 1 && std::holds_alternative<std::string>(content.parts[0])) {
        out["content"] = std::get<std::string>(content.parts[0]); // all templates know this, but not all know parts
    } else {
        Json parts = Json::array();
        for (auto & part : content.parts) {
            if (auto * text = std::get_if<std::string>(&part)) {
                parts.push_back({ { "type", "text" }, { "text", std::move(*text) } });
            } else if (auto * image = std::get_if<Image>(&part)) {
                parts.push_back({ { "type", "image" } });
                images.push_back(std::move(*image));
            } else {
                parts.push_back({ { "type", "audio" } });
                audios.push_back(std::move(std::get<Audio>(part)));
            }
        }
        out["content"] = std::move(parts);
    }
    messages_.push_back(std::move(out));
    move_to(images_, images);
    move_to(audios_, audios);
    return *this;
}

void Conversation::load(Json & message, std::vector<Image> & images, std::vector<Audio> & audios) const {
    if (!message.is_object() || !message.contains("role")) throw Error("a message must be an object with a role");
    const auto content = message.find("content");
    if (content == message.end() || !content->is_array()) return;
    for (auto & part : *content) {
        const std::string media = media_of(part);
        if (media.empty()) continue;
        if (media == "video") throw Error("videos in messages are not supported");
        if (!loader_) throw Error("a message has a part with " + media + ", but the conversation has no loader for it");
        auto loaded = loader_(nlohmann::json(part));
        if (std::holds_alternative<Image>(loaded) != (media == "image")) throw Error("the loader did not return " + media + " for a part with " + media);
        if (media == "image") images.push_back(std::move(std::get<Image>(loaded)));
        else audios.push_back(std::move(std::get<Audio>(loaded)));
        part = without_source(part, media);
    }
}

Conversation & Conversation::add(const std::string & json) {
    Json given = Json::parse(json, nullptr, false);
    if (given.is_discarded()) throw Error("the message is not valid JSON");
    if (!given.is_array()) given = Json::array({ std::move(given) });
    std::vector<Image> images;
    std::vector<Audio> audios;
    for (auto & message : given) load(message, images, audios);
    for (auto & message : given) messages_.push_back(std::move(message));
    move_to(images_, images);
    move_to(audios_, audios);
    return *this;
}

} // namespace transformers
