#pragma once

#include "openai_format.h"
#include "served_model.h"

#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>

// The Responses API of OpenAI: a chat as items, of which the server can remember the ones before.
namespace transformers::serve {

// What was said until some answer. Answers to the same one share it.
struct StoredResponse {
    std::shared_ptr<const StoredResponse> previous;
    Json                                  items; // of the request, and then of the answer
    Json                                  response;
};
using StoredResponsePtr = std::shared_ptr<const StoredResponse>;

// The last answers, in memory only. Can be used by many threads.
class ResponseStore {
public:
    void              add(StoredResponsePtr response, size_t bytes);
    StoredResponsePtr get(const std::string & id) const; // throws an ApiError when it is not there
    void              remove(const std::string & id);

private:
    static constexpr size_t kMost = 1000, kMostBytes = 64 << 20;

    mutable std::mutex                                          mutex_;
    std::map<std::string, std::pair<StoredResponsePtr, size_t>> responses_;
    std::deque<std::string>                                     order_; // the oldest first; can have some that were removed
    size_t                                                      bytes_ = 0;
};

struct ResponsesRequest {
    Json              chat;  // the same as a request for chat completions
    Json              items; // of this request
    StoredResponsePtr previous;
    bool              store = true;
};
ResponsesRequest read_responses(const Json & request, const ResponseStore & store);

// Puts the answer together while it is made, and tells `send` of each step.
class ResponseWriter {
public:
    using Send = std::function<void(const Json & event)>;

    ResponseWriter(const Json & request, const std::string & model, Send send);

    void begin();
    void on_token() { ++tokens_; }
    void on_event(const ResponseEvent & event);

    // Ends the answer, and returns the whole response. `keep` gets it before the client hears of the end, as it may go on at once.
    Json finish(const ServedModel::Generated & result, const std::function<void(const Json & response)> & keep);

private:
    void send(const char * type, Json event);
    void write(bool reasoning, const std::string & text); // into the item that is open, or a new one
    void close();
    void call(const Json & call);

    Json &      output() { return response_["output"]; }
    static Json part(bool reasoning, const std::string & text);

    Json        response_;
    Send        send_;
    size_t      sequence_ = 0, tokens_ = 0, reasoning_tokens_ = 0;
    bool        open_ = false, reasoning_ = false; // an item, and whether it is one of reasoning
    std::string text_;                             // of it
    ShownText   shown_;
};

} // namespace transformers::serve
