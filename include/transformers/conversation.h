#pragma once

#include "transformers/tasks.h"

#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace transformers {

/// Gets the image or the audio of a part of a message, such as {"type": "image", "url": "..."} or
/// {"type": "image_url", "image_url": {"url": "data:..."}}. The library itself reads no files, and has no network.
using MediaLoader = std::function<std::variant<Image, Audio>(const nlohmann::json & part)>;

/// The messages of a chat with their images and audio, as the input of a pipeline:
///
/// ```cpp
/// Conversation chat;
/// chat.user({ image, "What is this?" });
/// auto out = pipeline->run(chat, options);
/// chat.add(out.message);
/// chat.user("And what is next to it?");
/// ```
///
/// Text generation takes it too, when it has only text.
class Conversation {
public:
    using Part = std::variant<std::string, Image, Audio>;

    /// A text, or parts in the order in which the model sees them
    struct Content {
        Content(std::string text) : parts{ Part(std::move(text)) } {}
        Content(const char * text) : Content(std::string(text)) {}
        Content(std::vector<Part> parts) : parts(std::move(parts)) {}
        Content(std::initializer_list<Part> parts) : parts(parts) {}

        std::vector<Part> parts;
    };

    explicit Conversation(MediaLoader loader = {}) : loader_(std::move(loader)) {}

    Conversation & system(Content content) { return add("system", std::move(content)); }
    Conversation & user(Content content) { return add("user", std::move(content)); }
    Conversation & assistant(Content content) { return add("assistant", std::move(content)); }

    /// What a function returned that the model called. `id` is that of the call, if it has one.
    Conversation & tool(const std::string & name, Content content, const std::string & id = "");

    /// A message as JSON, such as TextGeneration::Output::message, or an array of them. The loader gets the images and the audio.
    /// When it throws, nothing was added.
    Conversation & add(const std::string & json);

    std::string                messages() const { return messages_.dump(); } ///< where {"type": "image"} stands for each image
    const std::vector<Image> & images() const { return images_; }
    const std::vector<Audio> & audios() const { return audios_; }
    size_t                     size() const { return messages_.size(); }
    void                       clear();

    operator Prompt() const { return Prompt::chat(messages(), options); }
    operator ImageTextToText::Input() const { return { *this, images_, audios_ }; }

    ChatOptions options; ///< tools, and what else the template takes

private:
    using Json = nlohmann::ordered_json; ///< keeps the order of the arguments of calls

    Conversation & add(const char * role, Content content, Json message = Json::object());
    void           load(Json & message, std::vector<Image> & images, std::vector<Audio> & audios) const;

    MediaLoader        loader_;
    Json               messages_ = Json::array();
    std::vector<Image> images_; ///< of all messages, in their order
    std::vector<Audio> audios_;
};

} // namespace transformers
