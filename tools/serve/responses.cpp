#include "responses.h"

#include <algorithm>
#include <ctime>
#include <initializer_list>
#include <vector>

namespace transformers::serve {

namespace {

[[noreturn]] void refuse(const std::string & message) { throw ApiError(400, message); }

const Json * find(const Json & object, const char * key) {
    const auto it = object.find(key);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

std::string string_of(const Json & object, const char * key) {
    const Json * value = find(object, key);
    if (!value || !value->is_string()) refuse(std::string("'") + key + "' must be a string");
    return value->get<std::string>();
}

// The content of an item, as that of a message for chat completions
Json content_of(const Json & content) {
    if (content.is_string()) return content;
    if (!content.is_array()) refuse("'content' must be a string or an array");
    Json out = Json::array();
    for (const auto & part : content) {
        const std::string type = part.is_object() ? part.value("type", "") : "";
        if (type == "input_text" || type == "output_text" || type == "text") out.push_back({ { "type", "text" }, { "text", string_of(part, "text") } });
        else if (type == "refusal") out.push_back({ { "type", "text" }, { "text", string_of(part, "refusal") } });
        else if (type == "input_image" && find(part, "image_url")) out.push_back({ { "type", "image_url" }, { "image_url", { { "url", string_of(part, "image_url") } } } });
        else if (type == "input_audio") out.push_back(part);
        else refuse("the content of a message can have parts of type input_text, input_image with an image_url, and input_audio, not '" + type + "'");
    }
    return out;
}

// Adds an item to messages for chat completions. What the model said and called at one time is one message there.
void add_item(const Json & item, Json & messages) {
    if (!item.is_object()) refuse("an item of 'input' must be an object");
    const std::string type      = item.value("type", "message");
    const auto        assistant = [&](std::initializer_list<const char *> taken) -> Json & {
        bool same = !messages.empty() && messages.back()["role"] == "assistant";
        for (const char * key : taken) same = same && !find(messages.back(), key);
        if (!same) messages.push_back({ { "role", "assistant" }, { "content", nullptr } });
        return messages.back();
    };
    if (type == "message") {
        const std::string role    = string_of(item, "role");
        const Json        content = content_of(item.value("content", Json()));
        if (role == "assistant") assistant({ "content", "tool_calls" })["content"] = content;
        else messages.push_back({ { "role", role }, { "content", content } });
    } else if (type == "reasoning") {
        std::string text;
        for (const char * key : { "content", "summary" }) {
            const Json * parts = find(item, key);
            if (!text.empty() || !parts) continue;
            if (!parts->is_array()) refuse(std::string("'") + key + "' of reasoning must be an array");
            for (const auto & part : *parts) text += string_of(part, "text");
        }
        if (!text.empty()) assistant({ "content", "tool_calls", "reasoning_content" })["reasoning_content"] = text;
    } else if (type == "function_call") {
        assistant({})["tool_calls"].push_back({ { "id", string_of(item, "call_id") }, { "type", "function" }, { "function", { { "name", string_of(item, "name") }, { "arguments", string_of(item, "arguments") } } } });
    } else if (type == "function_call_output") {
        messages.push_back({ { "role", "tool" }, { "tool_call_id", string_of(item, "call_id") }, { "content", content_of(item.value("output", Json())) } });
    } else {
        refuse("items of type '" + type + "' are not supported");
    }
}

} // namespace

void ResponseStore::add(StoredResponsePtr response, size_t bytes) {
    const std::string                 id = response->response["id"];
    const std::lock_guard<std::mutex> lock(mutex_);
    responses_[id] = { std::move(response), bytes };
    order_.push_back(id);
    bytes_ += bytes;
    while (order_.size() > kMost || (bytes_ > kMostBytes && order_.size() > 1)) {
        if (const auto it = responses_.find(order_.front()); it != responses_.end()) {
            bytes_ -= it->second.second;
            responses_.erase(it);
        }
        order_.pop_front();
    }
}

StoredResponsePtr ResponseStore::get(const std::string & id) const {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto                        it = responses_.find(id);
    if (it == responses_.end()) throw ApiError(404, "there is no response '" + id + "'; the server only remembers the last ones since it was started", "previous_response_not_found");
    return it->second.first;
}

void ResponseStore::remove(const std::string & id) {
    get(id);
    const std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = responses_.find(id); it != responses_.end()) {
        bytes_ -= it->second.second;
        responses_.erase(it);
    }
}

ResponsesRequest read_responses(const Json & request, const ResponseStore & store) {
    for (const char * key : { "background", "conversation", "prompt", "max_tool_calls", "moderation", "context_management", "top_logprobs" }) {
        const Json * value = find(request, key);
        if (value && *value != false && *value != 0) refuse(std::string("'") + key + "' is not supported");
    }
    if (const Json * truncation = find(request, "truncation"); truncation && *truncation != "disabled") refuse("'truncation' can only be disabled");
    if (const Json * include = find(request, "include")) {
        for (const auto & one : *include) {
            if (one != "reasoning.encrypted_content") refuse("'include' has something that is not supported"); // the reasoning comes in plain text
        }
    }

    ResponsesRequest out;
    if (const Json * keep = find(request, "store")) {
        if (!keep->is_boolean()) refuse("'store' must be true or false");
        out.store = *keep == true;
    }
    if (find(request, "previous_response_id")) out.previous = store.get(string_of(request, "previous_response_id"));

    const Json input = request.value("input", Json());
    if (input.is_string()) out.items = Json::array({ { { "type", "message" }, { "role", "user" }, { "content", input } } });
    else if (input.is_array()) out.items = input;
    else refuse("'input' must be a string or an array of items");

    Json messages = Json::array();
    if (find(request, "instructions")) messages.push_back({ { "role", "system" }, { "content", string_of(request, "instructions") } });
    std::vector<const Json *> parts{ &out.items };
    for (const auto * one = out.previous.get(); one; one = one->previous.get()) parts.push_back(&one->items);
    for (auto items = parts.rbegin(); items != parts.rend(); ++items) {
        for (const auto & item : **items) add_item(item, messages);
    }

    Json & chat      = out.chat;
    chat["messages"] = std::move(messages);
    for (const char * key : { "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed", "tool_choice", "chat_template_kwargs" }) {
        if (const Json * value = find(request, key)) chat[key] = *value;
    }
    if (const Json * most = find(request, "max_output_tokens")) chat["max_tokens"] = *most;
    if (const Json * reasoning = find(request, "reasoning"); reasoning && reasoning->is_object() && find(*reasoning, "effort")) chat["reasoning_effort"] = (*reasoning)["effort"];
    if (const Json * tools = find(request, "tools")) {
        if (!tools->is_array()) refuse("'tools' must be an array");
        chat["tools"] = Json::array();
        for (const auto & tool : *tools) {
            const std::string type = tool.is_object() ? tool.value("type", "") : "";
            if (type != "function") refuse("tools can only be of type function, not '" + type + "'");
            Json function{ { "name", string_of(tool, "name") } };
            for (const char * key : { "description", "parameters", "strict" }) {
                if (const Json * value = find(tool, key)) function[key] = *value;
            }
            chat["tools"].push_back({ { "type", "function" }, { "function", std::move(function) } });
        }
    }
    if (const Json * text = find(request, "text"); text && text->is_object()) {
        if (const Json * verbosity = find(*text, "verbosity"); verbosity && *verbosity != "medium") refuse("'verbosity' is not supported");
        if (const Json * format = find(*text, "format")) {
            const Json type         = format->is_object() ? format->value("type", Json()) : Json();
            chat["response_format"] = { { "type", type } };
            if (type == "json_schema") chat["response_format"]["json_schema"] = { { "schema", format->value("schema", Json()) } };
        }
    }
    return out;
}

ResponseWriter::ResponseWriter(const Json & request, const std::string & model, Send send) : send_(std::move(send)) {
    const auto given = [&](const char * key, Json otherwise) { return find(request, key) ? request[key] : otherwise; };
    response_        = {
        { "id", new_id("resp_") },
        { "object", "response" },
        { "created_at", std::time(nullptr) },
        { "status", "in_progress" },
        { "error", nullptr },
        { "incomplete_details", nullptr },
        { "instructions", given("instructions", nullptr) },
        { "max_output_tokens", given("max_output_tokens", nullptr) },
        { "metadata", given("metadata", Json::object()) },
        { "model", model },
        { "output", Json::array() },
        { "parallel_tool_calls", true },
        { "previous_response_id", given("previous_response_id", nullptr) },
        { "reasoning", given("reasoning", { { "effort", nullptr }, { "summary", nullptr } }) },
        { "store", given("store", true) },
        { "temperature", given("temperature", nullptr) },
        { "text", given("text", { { "format", { { "type", "text" } } } }) },
        { "tool_choice", given("tool_choice", "auto") },
        { "tools", given("tools", Json::array()) },
        { "top_p", given("top_p", nullptr) },
        { "truncation", "disabled" },
        { "usage", nullptr },
    };
}

void ResponseWriter::send(const char * type, Json event) {
    if (!send_) return;
    Json out{ { "type", type }, { "sequence_number", sequence_++ } };
    out.update(event);
    send_(out);
}

void ResponseWriter::begin() {
    send("response.created", { { "response", response_ } });
    send("response.in_progress", { { "response", response_ } });
}

Json ResponseWriter::part(bool reasoning, const std::string & text) {
    if (reasoning) return { { "type", "reasoning_text" }, { "text", text } };
    return { { "type", "output_text" }, { "text", text }, { "annotations", Json::array() }, { "logprobs", Json::array() } };
}

void ResponseWriter::write(bool reasoning, const std::string & text) {
    if (open_ && reasoning != reasoning_) close();
    if (!open_) {
        open_      = true;
        reasoning_ = reasoning;
        text_.clear();
        if (reasoning) output().push_back({ { "id", new_id("rs_") }, { "type", "reasoning" }, { "summary", Json::array() }, { "content", Json::array() }, { "status", "in_progress" } });
        else output().push_back({ { "id", new_id("msg_") }, { "type", "message" }, { "role", "assistant" }, { "content", Json::array() }, { "status", "in_progress" } });
        const size_t index = output().size() - 1;
        send("response.output_item.added", { { "output_index", index }, { "item", output().back() } });
        send("response.content_part.added", { { "item_id", output().back()["id"] }, { "output_index", index }, { "content_index", 0 }, { "part", part(reasoning, "") } });
    }
    if (text.empty()) return;
    text_ += text;
    Json event{ { "item_id", output().back()["id"] }, { "output_index", output().size() - 1 }, { "content_index", 0 }, { "delta", text } };
    if (!reasoning) event["logprobs"] = Json::array();
    send(reasoning ? "response.reasoning_text.delta" : "response.output_text.delta", std::move(event));
}

void ResponseWriter::close() {
    if (!open_) return;
    open_            = false;
    Json &     item  = output().back();
    const Json where = { { "item_id", item["id"] }, { "output_index", output().size() - 1 }, { "content_index", 0 } };
    Json       done = where, whole = where;
    done["text"] = text_;
    if (!reasoning_) done["logprobs"] = Json::array();
    whole["part"] = part(reasoning_, text_);
    item["content"].push_back(whole["part"]);
    item["status"] = "completed";
    send(reasoning_ ? "response.reasoning_text.done" : "response.output_text.done", std::move(done));
    send("response.content_part.done", std::move(whole));
    send("response.output_item.done", { { "output_index", output().size() - 1 }, { "item", item } });
}

void ResponseWriter::call(const Json & given) {
    close();
    const Json made = tool_call_json(given, 0, false);
    Json       item{ { "id", new_id("fc_") }, { "type", "function_call" }, { "call_id", made["id"] }, { "name", made["function"]["name"] }, { "arguments", "" }, { "status", "in_progress" } };
    const Json where{ { "item_id", item["id"] }, { "output_index", output().size() } };
    send("response.output_item.added", { { "output_index", output().size() }, { "item", item } });
    item["arguments"] = made["function"]["arguments"];
    item["status"]    = "completed";
    Json delta = where, done = where;
    delta["delta"]    = item["arguments"];
    done["name"]      = item["name"];
    done["arguments"] = item["arguments"];
    send("response.function_call_arguments.delta", std::move(delta));
    send("response.function_call_arguments.done", std::move(done));
    send("response.output_item.done", { { "output_index", output().size() }, { "item", item } });
    output().push_back(std::move(item));
}

void ResponseWriter::on_event(const ResponseEvent & event) {
    using Type = ResponseEvent::Type;
    if (event.field == "tool_calls") {
        if (event.type != Type::close) return;
        const Json value = Json::parse(event.value);
        for (const auto & one : value.is_array() ? value : Json::array({ value })) call(one);
    } else if (event.field == "content" || event.field == "reasoning_content") {
        const bool  reasoning = event.field == "reasoning_content";
        std::string text;
        if (event.type == Type::open) shown_ = {};
        if (event.type == Type::chunk && !event.dirty) text = shown_.add(event.text);
        if (event.type == Type::close) text = shown_.finish(Json::parse(event.value));
        if (!text.empty()) write(reasoning, text);
        if (event.type != Type::close) return;
        close();
        shown_ = {};
        if (reasoning) reasoning_tokens_ = tokens_;
    }
}

Json ResponseWriter::finish(const ServedModel::Generated & result, const std::function<void(const Json & response)> & keep) {
    const auto & made = result.output;
    const bool   said = !output().empty() && (output().back()["type"] == "message" || output().back()["type"] == "function_call");
    const bool   cut  = made.finish == FinishReason::length;
    if (!said && !(cut && !output().empty())) write(false, made.message_error.empty() ? "" : made.text); // there is always an answer, if only one without text
    close();
    response_["status"] = cut ? "incomplete" : "completed";
    if (cut) {
        response_["incomplete_details"] = { { "reason", "max_output_tokens" } };
        if (output().back()["type"] != "function_call") output().back()["status"] = "incomplete"; // calls are only there when they are whole
    }
    response_["usage"] = { { "input_tokens", made.prompt_tokens },
                           { "input_tokens_details", { { "cached_tokens", result.cached_tokens }, { "cache_write_tokens", 0 } } },
                           { "output_tokens", made.ids.size() },
                           { "output_tokens_details", { { "reasoning_tokens", std::min(reasoning_tokens_, made.ids.size()) } } },
                           { "total_tokens", made.prompt_tokens + made.ids.size() } };
    keep(response_);
    send(cut ? "response.incomplete" : "response.completed", { { "response", response_ } });
    return response_;
}

} // namespace transformers::serve
