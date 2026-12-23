#include "httplib.h" // first, for the headers of Windows

#include "server.h"

#include "math/resample_audio.h"
#include "media.h"
#include "openai_format.h"
#include "responses.h"
#include "transformers/error.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <thread>

namespace transformers::serve {

namespace {

constexpr size_t kMaxRequest = 32 << 20; // 17 minutes of WAV at 16 kHz
constexpr int    kPcmRate    = 24000;    // of OpenAI. The format does not say it.
constexpr size_t kMaxThreads = 64; // of requests that wait or are answered at the same time

std::string dump(const Json & json) { return json.dump(-1, ' ', false, Json::error_handler_t::replace); }

// Takes the same time wherever the first difference is.
bool same_secret(const std::string & a, const std::string & b) {
    size_t different = a.size() ^ b.size();
    for (size_t i = 0; i < a.size(); ++i) different |= static_cast<size_t>(static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b.empty() ? 0 : b[i % b.size()]));
    return different == 0;
}

// `host` can have a port.
bool is_this_computer(const std::string & host) {
    for (const std::string name : { "localhost", "127.0.0.1", "[::1]" }) {
        if (host == name || host.compare(0, name.size() + 1, name + ":") == 0) return true;
    }
    return host == "::1";
}

// Runs `f`, and turns what it throws into an error for the client.
template <class F> std::optional<ApiError> guarded(F && f) {
    try {
        f();
        return std::nullopt;
    } catch (const ApiError & e) {
        return e;
    } catch (const Cancelled &) {
        throw;
    } catch (const nlohmann::json::exception & e) {
        return ApiError(400, std::string("a field of the request has the wrong type: ") + e.what());
    } catch (const Error & e) {
        return ApiError(400, e.what());
    } catch (const std::exception & e) {
        return ApiError(500, e.what());
    }
}

// An answer that is sent while it is made: a thread writes the events, and that of the connection sends them. So a slow client
// does not hold up the model, and an error before the first event is still a normal one, with its status.
class EventStream {
public:
    ~EventStream() {
        abandoned_ = true;
        if (thread_.joinable()) thread_.join();
    }

    // `write` gets this stream, and returns when all is written.
    template <class F> void start(F && write) {
        thread_ = std::thread([this, write = std::forward<F>(write)]() mutable {
            std::optional<ApiError> error;
            try {
                error = guarded([&] { write(*this); });
            } catch (const Cancelled &) {
            }
            const std::lock_guard<std::mutex> lock(mutex_);
            error_ = std::move(error);
            ended_ = true;
            changed_.notify_all();
        });
    }

    void send(const Json & event) { write("data: " + dump(event) + "\n\n"); }
    void end() { write("data: [DONE]\n\n"); }

    void write(const std::string & bytes) {
        const std::lock_guard<std::mutex> lock(mutex_);
        text_ += bytes;
        changed_.notify_all();
    }
    bool abandoned() const { return abandoned_; }

    // Waits for the first event. Throws the error when there is none.
    void wait(const IsCancelled & gone) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (text_.empty() && !ended_) {
            changed_.wait_for(lock, std::chrono::milliseconds(200));
            if (gone()) throw Cancelled();
        }
        if (text_.empty()) {
            if (error_) throw ApiError(*error_);
            throw Cancelled();
        }
    }

    // Sends what there is; false when the client is gone.
    bool pump(httplib::DataSink & sink, bool events) {
        std::string text;
        bool        ended = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait_for(lock, std::chrono::milliseconds(200), [&] { return !text_.empty() || ended_; });
            text.swap(text_);
            ended = ended_;
            if (ended && error_ && !events) return false; // the client sees that it is not all
            if (ended && error_) text += "data: " + dump(error_->json()) + "\n\n";
        }
        if (!sink.is_writable() || (!text.empty() && !sink.write(text.data(), text.size()))) {
            abandoned_ = true;
            return false;
        }
        if (ended) sink.done();
        return true;
    }

private:
    std::mutex              mutex_;
    std::condition_variable changed_;
    std::string             text_;
    bool                    ended_ = false;
    std::optional<ApiError> error_;
    std::atomic<bool>       abandoned_{ false };
    std::thread             thread_; // last: it uses the others
};

} // namespace

struct Server::Impl {
    std::vector<std::unique_ptr<ServedModel>> models;
    ServerSettings                            settings;
    ResponseStore                             responses;
    httplib::Server                           http;
    std::atomic<bool>                         stopping{ false };
    const std::time_t                         started = std::time(nullptr);

    ServedModel & model_of(const Json & request) const {
        const Json name = request.value("model", Json());
        if (name.is_null()) return *models.front();
        for (const auto & model : models) {
            if (name == model->name()) return *model;
        }
        throw ApiError(404, "there is no model " + dump(name) + "; GET /v1/models lists those that there are", "model_not_found");
    }

    IsCancelled cancelled_with(const httplib::Request & request) const {
        return [this, &request] { return stopping || request.is_connection_closed(); };
    }

    static void answer(httplib::Response & response, const Json & json) { response.set_content(dump(json), "application/json"); }

    static void refuse(httplib::Response & response, const ApiError & error) {
        response.status = error.status;
        answer(response, error.json());
    }

    using Handler = std::function<void(const Json & body, const httplib::Request &, httplib::Response &)>;

    void post(const char * path, Handler handler) {
        answer_post(path, [handler = std::move(handler)](const httplib::Request & request, httplib::Response & response) {
            // Other types can be sent by any page of a browser without asking.
            if (request.get_header_value("Content-Type").rfind("application/json", 0) != 0) throw ApiError(415, "the Content-Type must be application/json");
            handler(parse_request(request.body), request, response);
        });
    }

    void answer_post(const char * path, std::function<void(const httplib::Request &, httplib::Response &)> handler) {
        http.Post(path, [handler = std::move(handler)](const httplib::Request & request, httplib::Response & response) {
            try {
                const auto error = guarded([&] { handler(request, response); });
                if (error) refuse(response, *error);
            } catch (const Cancelled &) {
                refuse(response, ApiError(503, "the request was cancelled")); // that nobody reads, unless the server ends
            }
        });
    }

    // `write` makes the events, or with another type the bytes.
    template <class F> void stream(const httplib::Request & request, httplib::Response & response, F && write, const char * type = "text/event-stream") {
        const auto events = std::make_shared<EventStream>();
        events->start(std::forward<F>(write));
        events->wait(cancelled_with(request));
        response.set_header("Cache-Control", "no-cache");
        response.set_header("X-Accel-Buffering", "no");
        response.set_chunked_content_provider(type, [events, is_events = std::string(type) == "text/event-stream"](size_t, httplib::DataSink & sink) { return events->pump(sink, is_events); });
    }

    Json head(const char * prefix, const char * object, const ServedModel & model) const {
        return { { "id", new_id(prefix) }, { "object", object }, { "created", std::time(nullptr) }, { "model", model.name() } };
    }

    void chat(const Json & body, const httplib::Request & request, httplib::Response & response) {
        ServedModel & model = model_of(body);
        ChatRequest   asked = read_chat(body, settings.max_tokens, [&] { return model.sampling_rate(); });
        if (!wants_stream(body)) {
            const auto result = model.generate(asked.input, std::move(asked.options), cancelled_with(request));
            bool       calls  = false;
            Json       out    = head("chatcmpl-", "chat.completion", model);
            Json       choice{ { "index", 0 }, { "message", message_json(result.output, calls) } };
            choice["finish_reason"] = finish_reason(result.output.finish, calls);
            out["choices"]          = Json::array({ std::move(choice) });
            out["usage"]            = usage_json(result.output, result.cached_tokens);
            return answer(response, out);
        }
        stream(request, response, [this, &model, asked = std::move(asked), usage = wants_usage(body), head = head("chatcmpl-", "chat.completion.chunk", model)](EventStream & events) mutable {
            const auto tell = [&](Json delta, const char * finish) {
                Json chunk = head;
                Json choice{ { "index", 0 }, { "delta", std::move(delta) } };
                choice["finish_reason"] = finish ? Json(finish) : Json();
                chunk["choices"]        = Json::array({ std::move(choice) });
                events.send(chunk);
            };
            bool   begun = false;
            size_t calls = 0;
            ShownText  content, reasoning;
            const auto begin = [&] {
                if (!begun) tell({ { "role", "assistant" }, { "content", "" } }, nullptr);
                begun = true;
            };
            asked.options.on_event = [&](size_t, const ResponseEvent & event) {
                begin();
                if (event.field == "tool_calls") {
                    if (event.type != ResponseEvent::Type::close) return true;
                    const Json value = Json::parse(event.value);
                    for (const auto & call : value.is_array() ? value : Json::array({ value })) {
                        tell({ { "tool_calls", Json::array({ tool_call_json(call, calls, true) }) } }, nullptr);
                        ++calls;
                    }
                } else if (event.field == "content" || event.field == "reasoning_content") {
                    ShownText & field = event.field == "content" ? content : reasoning;
                    std::string text;
                    if (event.type == ResponseEvent::Type::chunk && !event.dirty) text = field.add(event.text);
                    if (event.type == ResponseEvent::Type::close) text = field.finish(Json::parse(event.value));
                    if (!text.empty()) tell({ { event.field, std::move(text) } }, nullptr);
                }
                return true;
            };
            const auto result = model.generate(asked.input, std::move(asked.options), [&] { return stopping || events.abandoned(); });
            begin();
            if (!result.output.message_error.empty() && !calls && content.empty()) tell({ { "content", result.output.text } }, nullptr); // as in message_json()
            tell(Json::object(), finish_reason(result.output.finish, calls > 0));
            if (usage) {
                Json chunk       = head;
                chunk["choices"] = Json::array();
                chunk["usage"]   = usage_json(result.output, result.cached_tokens);
                events.send(chunk);
            }
            events.end();
        });
    }

    void respond(const Json & body, const httplib::Request & request, httplib::Response & response) {
        ServedModel & model = model_of(body);
        auto          asked = read_responses(body, responses);
        ChatRequest   chat  = read_chat(asked.chat, settings.max_tokens, [&] { return model.sampling_rate(); });
        auto          make  = [this, &model, body, asked = std::move(asked), chat = std::move(chat), size = request.body.size()](const ResponseWriter::Send & send, const IsCancelled & cancelled) mutable {
            ResponseWriter writer(body, model.name(), send);
            bool           begun = false;
            const auto     begin = [&] { // not earlier, as there can still be an error before
                if (!begun) writer.begin();
                begun = true;
            };
            chat.options.on_token = [&](const TextGeneration::Token &) {
                writer.on_token();
                return true;
            };
            chat.options.on_event = [&](size_t, const ResponseEvent & event) {
                begin();
                writer.on_event(event);
                return true;
            };
            const auto result = model.generate(chat.input, std::move(chat.options), cancelled);
            begin();
            return writer.finish(result, [&](const Json & whole) {
                if (!asked.store) return;
                StoredResponse stored{ asked.previous, asked.items, whole };
                stored.items.insert(stored.items.end(), whole["output"].begin(), whole["output"].end());
                responses.add(std::make_shared<const StoredResponse>(std::move(stored)), size + dump(whole).size());
            });
        };
        if (!wants_stream(body)) return answer(response, make({}, cancelled_with(request)));
        stream(request, response, [this, make = std::move(make)](EventStream & events) mutable {
            make([&](const Json & event) { events.write("event: " + event["type"].get<std::string>() + "\ndata: " + dump(event) + "\n\n"); }, [&] { return stopping || events.abandoned(); });
        });
    }

    void complete(const Json & body, const httplib::Request & request, httplib::Response & response) {
        ServedModel &     model = model_of(body);
        CompletionRequest asked = read_completion(body, settings.max_tokens);
        const auto        chunk = [head = head("cmpl-", "text_completion", model)](const std::string & text, const char * finish) {
            Json out = head;
            Json choice{ { "index", 0 }, { "text", text }, { "logprobs", nullptr } };
            choice["finish_reason"] = finish ? Json(finish) : Json();
            out["choices"]          = Json::array({ std::move(choice) });
            return out;
        };
        if (!wants_stream(body)) {
            const auto result = model.generate({ asked.prompt, {}, {} }, std::move(asked.options), cancelled_with(request));
            Json       out    = chunk(result.output.text, finish_reason(result.output.finish, false));
            out["usage"]      = usage_json(result.output, result.cached_tokens);
            return answer(response, out);
        }
        stream(request, response, [this, &model, chunk, asked = std::move(asked), usage = wants_usage(body)](EventStream & events) mutable {
            asked.options.on_token = [&](const TextGeneration::Token & token) {
                if (!token.text.empty()) events.send(chunk(token.text, nullptr));
                return true;
            };
            const auto result = model.generate({ asked.prompt, {}, {} }, std::move(asked.options), [&] { return stopping || events.abandoned(); });
            events.send(chunk("", finish_reason(result.output.finish, false)));
            if (usage) {
                Json last       = chunk("", nullptr);
                last["choices"] = Json::array();
                last["usage"]   = usage_json(result.output, result.cached_tokens);
                events.send(last);
            }
            events.end();
        });
    }

    void embed(const Json & body, const httplib::Request & request, httplib::Response & response) {
        ServedModel &          model = model_of(body);
        const EmbeddingRequest asked = read_embedding(body);
        const auto             found = model.embed(asked.texts, cancelled_with(request));
        Json                   data  = Json::array();
        for (size_t i = 0; i < found.vectors.size(); ++i) {
            data.push_back({ { "object", "embedding" }, { "index", i }, { "embedding", embedding_json(found.vectors[i].as<float>(), found.vectors[i].count(), asked) } });
        }
        answer(response, { { "object", "list" }, { "data", std::move(data) }, { "model", model.name() }, { "usage", { { "prompt_tokens", found.tokens }, { "total_tokens", found.tokens } } } });
    }

    void decide(const Json & body, const httplib::Request & request, httplib::Response & response) {
        ServedModel & model = model_of(body);
        const auto    input = Decision::Input::from_json(body.dump());
        Json          out{ { "model", model.name() } };
        out.update(Json::parse(model.decide(input, cancelled_with(request)).to_json(input)));
        answer(response, out);
    }

    void transcribe(bool translate, const httplib::Request & request, httplib::Response & response) {
        if (!request.is_multipart_form_data()) throw ApiError(415, "the Content-Type must be multipart/form-data");
        // A browser sends forms of any page without asking first, but says of which.
        const std::string origin = request.get_header_value("Origin");
        if (!origin.empty() && settings.cors_origin != "*" && origin != settings.cors_origin) throw ApiError(403, "web pages need --cors");
        if (!request.form.has_file("file")) throw ApiError(400, "'file' is missing");
        Form form;
        for (const auto & [name, field] : request.form.fields) form.emplace(name, field.content);
        ServedModel & model = model_of(form.count("model") ? Json{ { "model", form.find("model")->second } } : Json::object());
        auto          asked = read_transcription(form, translate);
        std::string   file  = request.form.get_file("file").content;
        if (asked.stream) {
            return stream(request, response, [this, &model, asked = std::move(asked), file = std::move(file)](EventStream & events) mutable {
                asked.options.on_text = [&](size_t, const std::string & text) {
                    events.send({ { "type", "transcript.text.delta" }, { "delta", text } });
                    return true;
                };
                const auto result = model.transcribe(file, std::move(asked.options), [&] { return stopping || events.abandoned(); });
                events.send({ { "type", "transcript.text.done" }, { "text", result.output.text } });
            });
        }
        using Format      = TranscriptionRequest::Format;
        const auto result = model.transcribe(file, asked.options, cancelled_with(request));
        if (asked.format == Format::text) response.set_content(result.output.text + "\n", "text/plain; charset=utf-8");
        else if (asked.format == Format::srt) response.set_content(subtitles(result.output.chunks, false), "application/x-subrip; charset=utf-8");
        else if (asked.format == Format::vtt) response.set_content(subtitles(result.output.chunks, true), "text/vtt; charset=utf-8");
        else answer(response, transcription_json(asked, result.output, result.seconds));
    }

    void speak(const Json & body, const httplib::Request & request, httplib::Response & response) {
        ServedModel &       model = model_of(body);
        const SpeechRequest asked = read_speech(body);
        if (asked.pcm) {
            return stream(request, response, [this, &model, asked](EventStream & events) {
                const auto send = [&](const Audio & audio) {
                    events.write(to_pcm16({ math::resample_audio(audio.samples.data(), audio.samples.size(), audio.sampling_rate, kPcmRate), kPcmRate }));
                };
                model.speak(asked.text, asked.voice, asked.language, asked.options, send, [&] { return stopping || events.abandoned(); });
            }, "audio/pcm");
        }
        Audio all;
        model.speak(asked.text, asked.voice, asked.language, asked.options, [&](Audio audio) {
            all.sampling_rate = audio.sampling_rate;
            all.samples.insert(all.samples.end(), audio.samples.begin(), audio.samples.end());
        }, cancelled_with(request));
        response.set_content(to_wav(all), "audio/wav");
    }

    void list(httplib::Response & response) const {
        Json data = Json::array();
        for (const auto & model : models) data.push_back({ { "id", model->name() }, { "object", "model" }, { "created", started }, { "owned_by", "transformers.cpp" } });
        answer(response, { { "object", "list" }, { "data", std::move(data) } });
    }

    void add_cors(httplib::Response & response) const {
        if (settings.cors_origin.empty()) return;
        response.set_header("Access-Control-Allow-Origin", settings.cors_origin);
        if (settings.cors_origin != "*") response.set_header("Vary", "Origin");
    }

    bool allowed(const httplib::Request & request) const {
        const std::string scheme = "Bearer ", given = request.get_header_value("Authorization");
        return settings.api_key.empty() || request.path == "/health" || (given.compare(0, scheme.size(), scheme) == 0 && same_secret(given.substr(scheme.size()), settings.api_key));
    }

    void set_up() {
        http.new_task_queue = [] { return new httplib::ThreadPool(8, kMaxThreads, kMaxThreads); };
        http.set_payload_max_length(kMaxRequest);
        http.set_tcp_nodelay(true); // tokens are small
        http.set_pre_routing_handler([this](const httplib::Request & request, httplib::Response & response) {
            if (request.method == "OPTIONS" && !settings.cors_origin.empty()) {
                response.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
                const std::string headers = request.get_header_value("Access-Control-Request-Headers");
                response.set_header("Access-Control-Allow-Headers", headers.empty() ? "Authorization, Content-Type" : headers);
                response.set_header("Access-Control-Max-Age", "600");
                response.status = 204;
                return httplib::Server::HandlerResponse::Handled;
            }
            // A web page can point its own name at this computer, and is then no longer a stranger to the browser. The name gives it away.
            if (settings.api_key.empty() && is_this_computer(settings.host) && !is_this_computer(request.get_header_value("Host"))) {
                refuse(response, ApiError(403, "without an API key, the server only answers at localhost"));
                return httplib::Server::HandlerResponse::Handled;
            }
            if (allowed(request)) return httplib::Server::HandlerResponse::Unhandled;
            refuse(response, ApiError(401, "the API key is missing or wrong", "invalid_api_key"));
            return httplib::Server::HandlerResponse::Handled;
        });
        http.set_post_routing_handler([this](const httplib::Request &, httplib::Response & response) { add_cors(response); });
        http.set_error_handler([](const httplib::Request & request, httplib::Response & response) { // those that no handler has answered
            if (!response.body.empty()) return;
            const std::string message = response.status == 404 ? "there is no " + request.method + " " + request.path : response.status == 413 ? "the request is too large" : "the request could not be read";
            answer(response, ApiError(response.status, message).json());
        });
        if (settings.log) {
            http.set_logger([](const httplib::Request & request, const httplib::Response & response) { std::fprintf(stderr, "%s %s %d\n", request.method.c_str(), request.path.c_str(), response.status); });
        }

        using std::placeholders::_1;
        using std::placeholders::_2;
        using std::placeholders::_3;
        post("/v1/chat/completions", std::bind(&Impl::chat, this, _1, _2, _3));
        post("/v1/responses", std::bind(&Impl::respond, this, _1, _2, _3));
        post("/v1/completions", std::bind(&Impl::complete, this, _1, _2, _3));
        post("/v1/embeddings", std::bind(&Impl::embed, this, _1, _2, _3));
        post("/v1/audio/speech", std::bind(&Impl::speak, this, _1, _2, _3));
        answer_post("/v1/audio/transcriptions", std::bind(&Impl::transcribe, this, false, _1, _2));
        answer_post("/v1/audio/translations", std::bind(&Impl::transcribe, this, true, _1, _2));
        post("/v1/systemone", std::bind(&Impl::decide, this, _1, _2, _3));
        // Those that the server remembers
        const auto stored = [this](bool removes) {
            return [this, removes](const httplib::Request & request, httplib::Response & response) {
                const auto error = guarded([&] {
                    const std::string id = request.matches[1];
                    if (!removes) return answer(response, responses.get(id)->response);
                    responses.remove(id);
                    answer(response, { { "id", id }, { "object", "response" }, { "deleted", true } });
                });
                if (error) refuse(response, *error);
            };
        };
        http.Get("/v1/responses/([A-Za-z0-9_]+)", stored(false));
        http.Delete("/v1/responses/([A-Za-z0-9_]+)", stored(true));
        http.Get("/v1/models", [this](const httplib::Request &, httplib::Response & response) { list(response); });
        http.Get("/health", [](const httplib::Request &, httplib::Response & response) { answer(response, { { "status", "ok" } }); });
    }
};

Server::Server(std::vector<std::unique_ptr<ServedModel>> models, ServerSettings settings) : impl_(std::make_unique<Impl>()) {
    if (models.empty()) throw Error("a server needs a model");
    impl_->models   = std::move(models);
    impl_->settings = std::move(settings);
    impl_->set_up();
}

Server::~Server() = default;

int Server::bind() {
    const auto & s    = impl_->settings;
    const int    port = s.port ? (impl_->http.bind_to_port(s.host, s.port) ? s.port : -1) : impl_->http.bind_to_any_port(s.host);
    if (port < 0) throw Error("cannot listen on " + s.host + ":" + std::to_string(s.port) + ": is the port in use?");
    return port;
}

void Server::run() {
    impl_->http.listen_after_bind();
    for (const auto & model : impl_->models) model->save_chats();
}

void Server::stop() {
    impl_->stopping = true;
    impl_->http.stop();
}

} // namespace transformers::serve
