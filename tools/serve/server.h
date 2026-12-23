#pragma once

#include "served_model.h"

#include <memory>
#include <string>
#include <vector>

namespace transformers::serve {

struct ServerSettings {
    std::string host = "localhost";
    int         port = 8000;           // 0: any that is free
    std::string api_key;               // clients must send it; empty: none
    std::string cors_origin;           // of pages that may use the server, or "*"; empty: none
    size_t      max_tokens = 2048;     // of an answer, when the request does not say it
    bool        log        = true;     // a line for each request, without its contents
};

// Answers HTTP requests in the format of OpenAI:
//   POST /v1/chat/completions, /v1/responses, /v1/completions, /v1/embeddings, /v1/audio/transcriptions, /v1/audio/translations,
//   /v1/audio/speech, /v1/systemone; GET /v1/models, /health
class Server {
public:
    Server(std::vector<std::unique_ptr<ServedModel>> models, ServerSettings settings);
    ~Server();

    int  bind(); // the port; throws when it is not free
    void run();  // until stop(); then saves the chats
    void stop(); // from another thread; ends what is being generated

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace transformers::serve
