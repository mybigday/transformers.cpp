#pragma once

#include "nlohmann/json.hpp"

#include <functional>
#include <optional>
#include <string>

// The formats that a field of a response template can have, as in utils/chat_parsing of Hugging Face `transformers`.
namespace transformers::tokenizer {

using Json = nlohmann::ordered_json; // the order of arguments is that of the model

using ContentParser = std::function<Json(const std::string & text)>;

// `name` is one of text, int, float, bool, json, xml-inline, kv-lines and python-call-list. Throws when `args` are wrong.
ContentParser make_content_parser(const std::string & name, const Json & args);

// Numbers as Python reads them: spaces around them and "1_000" are fine.
std::optional<Json> read_integer(const std::string & text);
std::optional<Json> read_float(const std::string & text); // not infinity or NaN, which JSON does not have

// Throws when it is not JSON, or is nested so deeply that no tool means it.
Json read_json(const std::string & text);

} // namespace transformers::tokenizer
