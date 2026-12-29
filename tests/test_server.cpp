#include "httplib.h" // first, for the headers of Windows

#include "fake_backend.h"
#include "media.h"
#include "openai_format.h"
#include "responses.h"
#include "server.h"
#include "voices.h"
#include "transformers/registry.h"

#include <atomic>
#include <cmath>
#include <thread>

using namespace transformers;
using namespace transformers::serve;

namespace {

// Words are tokens. "<think>" and so on are left to real models.
const char kTokenizer[] = R"({"added_tokens":[{"id":7,"content":"[END]","special":true}],"pre_tokenizer":{"type":"Metaspace","replacement":"_","prepend_scheme":"never"},
    "decoder":{"type":"Metaspace","replacement":"_","prepend_scheme":"never"},
    "model":{"type":"WordLevel","unk_token":"zero","vocab":{"zero":0,"_one":1,"_two":2,"_three":3,"_four":4,"_five":5,"_six":6,"[END]":7}}})";
const char kTokenizerConfig[] = R"({"eos_token":"[END]","pad_token":"[END]","chat_template":"{% for m in messages %} {{ m.content }}{% endfor %}{% if tools %} six{% endif %}"})";

// Goes on with the next number, and ends after six.
Graph counting(std::atomic<int> & runs, std::atomic<int> & delay) {
    Graph g{ { info("input_ids", DType::i64, { -1, -1 }) }, { info("logits", DType::f32, { -1, -1, 8 }) }, {} };
    g.run = [&](const ValueMap & in) {
        ++runs;
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        const Tensor  id = in.at("input_ids")->to_cpu();
        const int64_t rows = id.shape()[0], n = id.shape()[1];
        Tensor        out(DType::f32, { rows, n, 8 });
        for (int64_t i = 0; i < rows * n; ++i) out.as<float>()[i * 8 + (delay ? 1 : std::min<int64_t>(id.as<int64_t>()[i] + 1, 7))] = 9;
        return ValueMap{ { "logits", make_value(out) } };
    };
    return g;
}

std::vector<Json> events_of(const std::string & body) {
    std::vector<Json> out;
    size_t            at = 0;
    for (size_t end; (end = body.find("\n\n", at)) != std::string::npos; at = end + 2) {
        CHECK(body.compare(at, 6, "data: ") == 0);
        const std::string data = body.substr(at + 6, end - at - 6);
        if (data != "[DONE]") out.push_back(Json::parse(data));
        else CHECK(end + 2 == body.size());
    }
    return out;
}

#define CHECK_API_ERROR(expr, code, text)                                      \
    do {                                                                       \
        int         got = 0;                                                   \
        std::string message;                                                   \
        try {                                                                  \
            (void) (expr);                                                     \
        } catch (const ApiError & e) {                                         \
            got     = e.status;                                                \
            message = e.what();                                                \
        }                                                                      \
        CHECK(got == code && message.find(text) != std::string::npos);         \
    } while (0)

void test_requests() {
    const auto read = [](const char * text) { return read_chat(parse_request(text), 100, [] { return 16000; }); };
    // As a client sends back what it got
    const auto chat = read(R"({"messages":[{"role":"developer","content":"a"},{"role":"user","content":[{"type":"text","text":"b"},{"type":"text","text":"c"}]},
        {"role":"assistant","content":null,"tool_calls":[{"id":"x1","type":"function","function":{"name":"f","arguments":"{\"n\": 1}"}}]},{"role":"tool","tool_call_id":"x1","content":"2"}],
        "tools":[{"type":"function","function":{"name":"f"}}],"temperature":0,"max_tokens":null,"stop":"z","reasoning_effort":"none","logit_bias":{"3":-100}})");
    CHECK(Json::parse(chat.input.prompt.text) == Json::parse(R"([{"role":"system","content":"a"},{"role":"user","content":"bc"},
        {"role":"assistant","content":"","tool_calls":[{"id":"x1","type":"function","function":{"name":"f","arguments":{"n":1}}}]},{"role":"tool","tool_call_id":"x1","content":"2","name":"f"}])"));
    CHECK(Json::parse(chat.input.prompt.chat_options->tools).size() == 1 && Json::parse(chat.input.prompt.chat_options->variables)["enable_thinking"] == false);
    CHECK(chat.options.do_sample == false && !chat.options.temperature && chat.options.max_new_tokens == 100u && chat.options.stop_strings == std::vector<std::string>{ "z" });
    CHECK(chat.options.sequence_bias->at(0) == std::make_pair(std::vector<int64_t>{ 3 }, -100.0));
    CHECK(read(R"({"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})").input.prompt.chat_options->tools.empty());

    CHECK_API_ERROR(parse_request("[1]"), 400, "must be a JSON object");
    CHECK_API_ERROR(parse_request("{\"a\":" + std::string(100000, '[')), 400, "nested too deeply");
    CHECK_API_ERROR(read(R"({"messages":[]})"), 400, "at least one message");
    CHECK_API_ERROR(read(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://localhost/x.png"}}]}]})"), 400, "data: URLs");
    CHECK_API_ERROR(read(R"({"messages":[{"role":"user","content":"a"}],"n":2})"), 400, "'n' can only be 1");
    CHECK_API_ERROR(read(R"({"messages":[{"role":"user","content":"a"}],"max_tokens":-1})"), 400, "out of range");
    CHECK_API_ERROR(read(R"({"messages":[{"role":"user","content":"a"}],"tool_choice":"required"})"), 400, "tool_choice");
    CHECK_API_ERROR(read(R"({"messages":[{"role":"user","content":"a"}],"logprobs":true})"), 400, "'logprobs' is not supported");
    CHECK_API_ERROR(read_embedding(parse_request(R"({"input":[1,2]})")), 400, "'input' must be");

    const auto penalized = read(R"({"messages":[{"role":"user","content":"a"}],"frequency_penalty":0.5,"presence_penalty":1})");
    GenerationContext context;
    context.prompt = { 1 };
    const auto processor = penalized.options.logits_processors.at(0)(context);
    float      logits[4] = {};
    processor->process({ 1, 2, 3, 2 }, logits, 4);
    CHECK(logits[1] == 0 && logits[2] == -2 && logits[3] == -1.5f);

    ShownText shown;
    CHECK(shown.add("\n") == "" && shown.empty() && shown.add("\n a b ") == "a b" && shown.add("c\n") == " c" && shown.finish("a b c") == "");
    ShownText kept;
    CHECK(kept.add("a\n") == "a" && kept.finish("a\n") == "\n");

    EmbeddingRequest base64;
    base64.base64        = true;
    base64.dimensions    = 1;
    const float vector[] = { 3, 4 };
    CHECK(embedding_json(vector, 2, base64) == "AACAPw=="); // 1
    base64.dimensions = 3;
    CHECK_API_ERROR(embedding_json(vector, 2, base64), 400, "2 dimensions");

    TextGeneration::Output output;
    output.message = R"({"role":"assistant","reasoning_content":"\n","tool_calls":[{"type":"function","function":{"name":"f","arguments":{"n":1}}}]})";
    bool       calls   = false;
    const Json message = message_json(output, calls);
    CHECK(calls && message["content"].is_null() && !message.contains("reasoning_content") && message["tool_calls"][0]["function"]["arguments"] == "{\"n\":1}");
    CHECK(message["tool_calls"][0]["id"].get<std::string>().size() == 29);
}

// A PNG with 2 x 1 pixels, red and blue
const char kPng[] = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg==";

void test_media() {
    CHECK(encode_base64("a") == "YQ==" && encode_base64("abc") == "YWJj" && decode_base64("YWJj") == "abc" && decode_base64("YQ") == "a" && decode_base64("-_8=") == "\xfb\xff");
    CHECK_API_ERROR(decode_base64("a b"), 400, "base64");

    const Image image = decode_image(decode_base64(kPng));
    CHECK(image.width == 2 && image.height == 1 && image.pixels == std::vector<uint8_t>({ 255, 0, 0, 0, 0, 255 }));
    CHECK_API_ERROR(decode_image("GIF89a"), 400, "JPEG or PNG");
    CHECK_API_ERROR(decode_image(""), 400, "JPEG or PNG");

    Audio audio{ std::vector<float>(800, 0.5f), 8000 };
    audio.samples[0]  = 2; // too loud
    const Audio again = decode_audio(to_wav(audio), 8000);
    CHECK(again.sampling_rate == 8000 && again.samples.size() == 800 && again.samples[0] > 0.999f && std::abs(again.samples[1] - 0.5f) < 1e-4f);
    CHECK(decode_audio(to_wav(audio), 16000).samples.size() == 1600);
    CHECK_API_ERROR(decode_audio("not audio", 16000), 400, "WAV, MP3 or FLAC");

    const auto chat = read_chat({ { "messages", { { { "role", "user" }, { "content", { { { "type", "image_url" }, { "image_url", { { "url", std::string("data:image/png;base64,") + kPng } } } }, { { "type", "text" }, { "text", "a" } },
        { { "type", "input_audio" }, { "input_audio", { { "data", encode_base64(to_wav(audio)) }, { "format", "wav" } } } } } } } } } }, 100, [] { return 16000; });
    CHECK(chat.input.images.size() == 1 && chat.input.audios.size() == 1 && chat.input.audios[0].sampling_rate == 16000);
    CHECK(Json::parse(chat.input.prompt.text)[0]["content"] == Json::parse(R"([{"type":"image"},{"type":"text","text":"a"},{"type":"audio"}])"));
}

void test_speech(const std::filesystem::path & dir) {
    using Format      = TranscriptionRequest::Format;
    const auto plain  = read_transcription({ { "language", "en" }, { "temperature", "0" } }, false);
    CHECK(plain.format == Format::json && plain.options.language == "en" && plain.options.do_sample == false && plain.options.task.empty());
    const auto both = read_transcription({ { "response_format", "verbose_json" }, { "timestamp_granularities[]", "word" }, { "timestamp_granularities[]", "segment" } }, true);
    CHECK(both.words && both.segments && both.options.timestamps == AutomaticSpeechRecognition::Timestamps::word && both.options.task == "translate");
    CHECK_API_ERROR(read_transcription({ { "prompt", "x" } }, false), 400, "'prompt' is not supported");
    CHECK_API_ERROR(read_transcription({ { "response_format", "srt" }, { "stream", "true" } }, false), 400, "streamed");

    AutomaticSpeechRecognition::Output heard;
    heard.text   = "Hi. You.";
    heard.chunks = { { " Hi.", 0, 0.5 }, { " You.", 3661.25, 3662 } };
    CHECK(subtitles(heard.chunks, false) == "1\n00:00:00,000 --> 00:00:00,500\nHi.\n\n2\n01:01:01,250 --> 01:01:02,000\nYou.\n\n");
    CHECK(subtitles(heard.chunks, true).compare(0, 40, "WEBVTT\n\n00:00:00.000 --> 00:00:00.500\nHi") == 0);
    const Json detailed = transcription_json(both, heard, 3663);
    CHECK(detailed["words"][1]["word"] == "You." && detailed["segments"].size() == 2 && detailed["duration"] == 3663.0);

    const auto said = read_speech(parse_request(R"({"input":"a","voice":{"id":"b"},"response_format":"pcm","speed":2})"));
    CHECK(said.pcm && said.voice == "b" && said.options.speed == 2.0);
    CHECK_API_ERROR(read_speech(parse_request(R"({"input":"a","response_format":"mp3"})")), 400, "wav or pcm");
    CHECK_API_ERROR(read_speech(parse_request(R"({"input":" "})")), 400, "no text");

    CHECK(speech_parts(" One. Two. ") == std::vector<std::string>{ "One. Two." } && speech_parts(" ").empty());
    std::string text, joined;
    for (int i = 0; i < 40; ++i) text += "It costs 3.5 today. ";
    for (const auto & part : speech_parts(text)) {
        CHECK(part.size() <= 300 && part.compare(part.size() - 6, 6, "today.") == 0);
        joined += part + " ";
    }
    CHECK(joined == text);
    const auto unbroken = speech_parts(std::string(700, 'a'));
    CHECK(unbroken.size() == 3 && unbroken[0].size() == 300 && unbroken[2].size() == 100);
    text.clear();
    for (int i = 0; i < 70; ++i) text += "你好。"; // 3 letters of 3
    for (const auto & part : speech_parts(text)) CHECK(part.size() % 9 == 0 && part.size() <= 300);

    const float numbers[] = { 1, 2 };
    write(dir / "voices/voices/a.bin", std::string(reinterpret_cast<const char *>(numbers), sizeof numbers));
    write(dir / "own/b.json", R"({"text":"x"})");
    const auto           own = open_directory(dir / "own");
    const Voices         voices(*open_directory(dir / "voices"), own.get());
    TextToAudio::Options options;
    choose_voice(voices, "a", options);
    CHECK(options.speaker_embeddings == std::vector<float>({ 1, 2 }));
    choose_voice(voices, "b", options);
    CHECK(options.speaker["text"] == "x");
    CHECK_API_ERROR(choose_voice(voices, "alloy", options), 400, "only: a, b");
    CHECK_API_ERROR(choose_voice(voices, "", options), 400, "'voice' is missing");
    choose_voice(Voices(), "alloy", options); // a model with one voice

    const std::vector<std::pair<std::string, Phonemizer>> phonemizers{ { "en-us", [](const std::string &) { return "1"; } }, { "fr", [](const std::string &) { return "2"; } } };
    CHECK((*phonemizer_for(phonemizers, "", "alloy"))("") == "1" && (*phonemizer_for(phonemizers, "", "ff_siwis"))("") == "2" && (*phonemizer_for(phonemizers, "fr", ""))("") == "2" && !phonemizer_for({}, "fr", ""));
    CHECK_API_ERROR(phonemizer_for(phonemizers, "de", ""), 400, "no phonemizer for 'de'");
}

void test_responses() {
    ResponseStore store;
    const auto    read = [&](const char * text) { return read_responses(parse_request(text), store); };
    const auto    all  = read(R"({"instructions":"be nice","input":[{"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_image","image_url":"data:x"}]},
        {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"hm"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"b"}]},
        {"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},{"type":"function_call","call_id":"c2","name":"f","arguments":"{}"},
        {"type":"function_call_output","call_id":"c1","output":"1"},{"type":"message","role":"assistant","content":"d"}],
        "tools":[{"type":"function","name":"f","parameters":{}}],"max_output_tokens":5,"reasoning":{"effort":"low"},"text":{"format":{"type":"json_schema","name":"n","schema":{"type":"object"}}}})");
    CHECK(all.chat == Json::parse(R"({"messages":[{"role":"system","content":"be nice"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:x"}}]},
        {"role":"assistant","content":[{"type":"text","text":"b"}],"reasoning_content":"hm","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c1","content":"1"},{"role":"assistant","content":"d"}],"max_tokens":5,"reasoning_effort":"low","tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
        "response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}})"));
    CHECK_API_ERROR(read(R"({"input":"a","previous_response_id":"resp_x"})"), 404, "only remembers");
    CHECK_API_ERROR(read(R"({"input":"a","tools":[{"type":"web_search"}]})"), 400, "not 'web_search'");
    CHECK_API_ERROR(read(R"({"input":"a","background":true})"), 400, "'background' is not supported");
    CHECK_API_ERROR(read(R"({"input":[{"type":"item_reference","id":"x"}]})"), 400, "'item_reference'");
    CHECK_API_ERROR(read(R"({})"), 400, "'input' must be");

    // The events of an answer with thoughts, text and a call
    std::vector<Json> events;
    ResponseWriter    writer(parse_request(R"({"input":"a"})"), "m", [&](const Json & event) { events.push_back(event); });
    using Type = ResponseEvent::Type;
    writer.begin();
    const auto tell = [&](Type type, const char * field, const char * text, const char * value = "") { writer.on_event({ type, field, text, false, value }); };
    tell(Type::open, "reasoning_content", "");
    writer.on_token();
    tell(Type::chunk, "reasoning_content", "\nhm\n");
    tell(Type::close, "reasoning_content", "", "\"\\nhm\"");
    writer.on_token();
    tell(Type::open, "content", "");
    tell(Type::chunk, "content", "\n\nb");
    tell(Type::chunk, "content", " c");
    tell(Type::close, "content", "", "\"b c\"");
    tell(Type::close, "tool_calls", "", R"({"type":"function","function":{"name":"f","arguments":{"n":1}}})");
    ServedModel::Generated made;
    made.output.ids           = { 1, 2, 3 };
    made.output.prompt_tokens = 4;
    made.output.finish        = FinishReason::stop;
    Json       kept;
    const Json whole = writer.finish(made, [&](const Json & response) { kept = response; });
    CHECK(kept == whole && whole["status"] == "completed" && whole["output"].size() == 3 && whole["output"][0]["content"][0]["text"] == "hm" && whole["output"][1]["content"][0]["text"] == "b c");
    CHECK(whole["output"][2]["arguments"] == "{\"n\":1}" && whole["usage"]["total_tokens"] == 7 && whole["usage"]["output_tokens_details"]["reasoning_tokens"] == 1);
    std::string names;
    for (size_t i = 0; i < events.size(); ++i) {
        CHECK(events[i]["sequence_number"] == i);
        names += events[i]["type"].get<std::string>().substr(9) + " ";
    }
    CHECK(names == "created in_progress output_item.added content_part.added reasoning_text.delta reasoning_text.done content_part.done output_item.done output_item.added content_part.added output_text.delta "
                   "output_text.delta output_text.done content_part.done output_item.done output_item.added function_call_arguments.delta function_call_arguments.done output_item.done completed ");

    // What is said goes back as it came.
    const auto add = [&](const char * id, StoredResponsePtr previous, Json items, size_t bytes) {
        store.add(std::make_shared<const StoredResponse>(StoredResponse{ std::move(previous), std::move(items), { { "id", id } } }), bytes);
    };
    add("r1", nullptr, whole["output"], 100);
    const auto next = read(R"({"previous_response_id":"r1","input":[{"type":"function_call_output","call_id":"x","output":"2"}]})");
    CHECK(next.chat["messages"].size() == 2 && next.chat["messages"][0]["reasoning_content"] == "hm" && next.chat["messages"][0]["tool_calls"].size() == 1 && next.previous == store.get("r1"));
    add("r2", next.previous, next.items, 100);
    CHECK(read(R"({"previous_response_id":"r2","input":"e"})").chat["messages"].size() == 3);
    store.remove("r1"); // which the next one still has
    CHECK_API_ERROR(store.get("r1"), 404, "no response 'r1'");
    CHECK(read(R"({"previous_response_id":"r2","input":"e"})").chat["messages"].size() == 3);
    add("r3", nullptr, Json::array(), 64 << 20); // too much for all of them
    CHECK_API_ERROR(store.get("r2"), 404, "r2");
    CHECK(store.get("r3") != nullptr);
}

void test_http(const std::filesystem::path & dir) {
    std::atomic<int> runs{ 0 }, delay{ 0 };
    const auto       backend  = std::make_shared<FakeBackend>();
    backend->extension       = ".tflite"; // which needs no cache
    backend->graphs["model"] = counting(runs, delay);
    write(dir / "count/config.json", R"({"model_type":"gpt2","architectures":["GPT2LMHeadModel"],"vocab_size":8,"eos_token_id":7,"n_positions":64})");
    write(dir / "count/tokenizer.json", kTokenizer);
    write(dir / "count/tokenizer_config.json", kTokenizerConfig);
    write(dir / "count/model.tflite", "x");

    // Chats that go on after the server was started again
    {
        ModelSettings keeps;
        keeps.cache_dir   = dir / "chats";
        const auto served = [&](const char * name) { return std::make_unique<ServedModel>(name, open_directory(dir / "count"), backend, keeps, std::make_shared<const Registry>(Registry::builtin())); };
        const auto ask    = [&](ServedModel & model, const std::string & text, size_t & events) {
            TextGeneration::Options options;
            options.max_new_tokens = 2;
            options.on_event       = [&](size_t, const ResponseEvent &) { return ++events > 0; };
            return model.generate(ImageTextToText::Input{ Prompt(text), {}, {} }, options, {});
        };
        const auto files = [&] { return std::distance(std::filesystem::directory_iterator(keeps.cache_dir), std::filesystem::directory_iterator()); };
        size_t     events = 0;
        auto       model  = served("a/b");
        const auto text   = ask(*model, "one two", events).output.text;
        model->save_chats();
        CHECK(files() == 2 && std::filesystem::exists(keeps.cache_dir / "a%2Fb.json"));
        model = served("a/b");
        model->load();
        model->save_chats(); // not used: the file stays
        CHECK(files() == 2);
        model = served("a/b");
        const auto again = ask(*model, "one two three", events);
        CHECK(again.cached_tokens > 0 && again.output.text == ask(*served("other"), "one two three", events).output.text);
        model->save_chats();
        CHECK(files() == 2);
        // Another model with the same name
        write(dir / "count/model.tflite", "y");
        model            = served("a/b");
        const auto fresh = ask(*model, "one two three", events);
        CHECK(fresh.cached_tokens == 0 && fresh.output.text == again.output.text);
        write(dir / "count/model.tflite", "x");
        // A damaged index or cache is no reason to fail.
        for (const auto & entry : std::filesystem::directory_iterator(keeps.cache_dir)) std::ofstream(entry.path(), std::ios::trunc) << "{";
        model = served("a/b");
        CHECK(ask(*model, "one two", events).output.text == text);
        write(keeps.cache_dir / "a%2Fb.json", R"({"chats":[{"file":"../count/model.tflite","text":"one two"}]})");
        model = served("a/b");
        CHECK(ask(*model, "one two", events).output.text == text);
        model->save_chats();
        CHECK(std::filesystem::exists(dir / "count/model.tflite"));
    }

    std::vector<std::unique_ptr<ServedModel>> models;
    models.push_back(std::make_unique<ServedModel>("count", open_directory(dir / "count"), backend, ModelSettings(), std::make_shared<const Registry>(Registry::builtin())));
    CHECK(models[0]->load() == "text-generation");
    ServerSettings settings;
    settings.host        = "127.0.0.1";
    settings.port        = 0;
    settings.log         = false;
    {
        std::vector<std::unique_ptr<ServedModel>> same;
        same.push_back(std::make_unique<ServedModel>("count", open_directory(dir / "count"), backend, ModelSettings(), std::make_shared<const Registry>(Registry::builtin())));
        Server          open(std::move(same), settings); // without a key
        const int       port = open.bind();
        std::thread     running([&] { open.run(); });
        httplib::Client client("127.0.0.1", port);
        CHECK(client.Get("/v1/models")->status == 200);
        CHECK(client.Get("/v1/models", httplib::Headers{ { "Host", "localhost:80" } })->status == 200 && client.Get("/v1/models", httplib::Headers{ { "Host", "[::1]:80" } })->status == 200);
        CHECK(client.Get("/v1/models", httplib::Headers{ { "Host", "attacker.example:80" } })->status == 403);
        open.stop();
        running.join();
    }
    settings.api_key     = "secret";
    settings.cors_origin = "https://app.example";
    Server          server(std::move(models), settings);
    const int       port = server.bind();
    std::thread     running([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(20);
    const auto post = [&](const char * path, const std::string & body) {
        auto result = client.Post(path, body, "application/json");
        CHECK(result);
        return *result;
    };

    CHECK(client.Get("/health")->status == 200);
    CHECK(client.Get("/v1/models")->status == 401);
    client.set_bearer_token_auth("secre");
    CHECK(client.Get("/v1/models")->status == 401);
    client.set_bearer_token_auth("secret");
    const auto list = client.Get("/v1/models");
    CHECK(list->status == 200 && Json::parse(list->body)["data"][0]["id"] == "count" && list->get_header_value("Access-Control-Allow-Origin") == "https://app.example");
    httplib::Client browser("127.0.0.1", port); // asks without the key
    const auto      preflight = browser.Options("/v1/chat/completions", { { "Access-Control-Request-Headers", "authorization, x-stainless-os" } });
    CHECK(preflight->status == 204 && preflight->get_header_value("Access-Control-Allow-Headers") == "authorization, x-stainless-os");
    CHECK(client.Post("/v1/chat/completions", "{}", "text/plain")->status == 415);
    CHECK(client.Get("/nothing")->status == 404 && Json::parse(client.Get("/nothing")->body)["error"]["message"] == "there is no GET /nothing");

    const std::string two  = R"("messages":[{"role":"user","content":"one two"}])";
    const auto        chat = Json::parse(post("/v1/chat/completions", "{" + two + "}").body);
    CHECK(chat["object"] == "chat.completion" && chat["model"] == "count" && chat["choices"][0]["message"]["content"] == "three four five six" && chat["choices"][0]["finish_reason"] == "stop");
    CHECK(chat["usage"]["prompt_tokens"] == 2 && chat["usage"]["completion_tokens"].get<int>() >= 4);
    const auto cut = Json::parse(post("/v1/chat/completions", "{\"model\":\"count\",\"max_tokens\":2," + two + "}").body);
    CHECK(cut["choices"][0]["message"]["content"] == "three four" && cut["choices"][0]["finish_reason"] == "length");

    const auto streamed = post("/v1/chat/completions", "{\"stream\":true,\"stream_options\":{\"include_usage\":true}," + two + "}");
    CHECK(streamed.status == 200 && streamed.get_header_value("Content-Type") == "text/event-stream");
    std::string text;
    const auto  events = events_of(streamed.body);
    for (size_t i = 0; i + 2 < events.size(); ++i) text += events[i]["choices"][0]["delta"].value("content", "");
    CHECK(text == "three four five six" && events[0]["choices"][0]["delta"]["role"] == "assistant" && events[events.size() - 2]["choices"][0]["finish_reason"] == "stop");
    CHECK(events.back()["choices"].empty() && events.back()["usage"]["total_tokens"] == chat["usage"]["total_tokens"]);

    const auto completion = Json::parse(post("/v1/completions", R"({"prompt":" one two","stop":[" six"]})").body);
    CHECK(completion["object"] == "text_completion" && completion["choices"][0]["text"] == " three four five" && completion["choices"][0]["finish_reason"] == "stop");
    text.clear();
    for (const auto & event : events_of(post("/v1/completions", R"({"prompt":" one two","stream":true})").body)) text += event["choices"][0]["text"].get<std::string>();
    CHECK(text == " three four five six");

    const auto first = Json::parse(post("/v1/responses", R"({"input":"one two"})").body);
    CHECK(first["object"] == "response" && first["status"] == "completed" && first["output"][0]["content"][0]["text"] == "three four five six");
    const std::string id = first["id"];
    CHECK(Json::parse(client.Get("/v1/responses/" + id)->body) == first);
    const auto second = post("/v1/responses", "{\"stream\":true,\"max_output_tokens\":1,\"store\":false,\"input\":\"one\",\"previous_response_id\":\"" + id + "\"}").body;
    CHECK(second.compare(0, 31, "event: response.created\ndata: {") == 0);
    const auto last_event = Json::parse(second.substr(second.rfind("data: ") + 6));
    CHECK(last_event["type"] == "response.incomplete" && last_event["response"]["output"][0]["content"][0]["text"] == "two" && last_event["response"]["usage"]["input_tokens"] == 7);
    CHECK(client.Get("/v1/responses/" + last_event["response"]["id"].get<std::string>())->status == 404); // not stored
    CHECK(client.Delete("/v1/responses/" + id)->status == 200 && client.Get("/v1/responses/" + id)->status == 404);

    // Forms
    const httplib::UploadFormDataItems form{ { "file", "x", "a.wav", "audio/wav" }, { "model", "count", "", "" } };
    const auto                         unheard = client.Post("/v1/audio/transcriptions", form);
    CHECK(unheard->status == 400 && Json::parse(unheard->body)["error"]["message"] == "the model 'count' cannot do automatic-speech-recognition");
    CHECK(client.Post("/v1/audio/transcriptions", httplib::Headers{ { "Origin", "https://attacker.example" } }, form)->status == 403);
    CHECK(post("/v1/audio/transcriptions", "{}").status == 415);
    CHECK(post("/v1/audio/speech", R"({"input":"a","voice":"b"})").status == 400);
    CHECK(post("/v1/chat/completions", R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]})").status == 400);

    // Errors have their status, also when a stream was asked for.
    CHECK(post("/v1/chat/completions", "{\"model\":\"other\"," + two + "}").status == 404);
    CHECK(post("/v1/chat/completions", "not JSON").status == 400);
    CHECK(post("/v1/chat/completions", R"({"stream":true,"messages":[{"role":7}]})").status == 400);
    CHECK(post("/v1/systemone", R"({"state":"a","questions":{"q":{"type":"noul","instructions":"b"}}})").status == 400);

    // A client that leaves ends its answer, and the next one gets its turn.
    delay                 = 20;
    const int       before = runs;
    httplib::Client leaving("127.0.0.1", port);
    leaving.set_bearer_token_auth("secret");
    size_t got = 0;
    leaving.Post("/v1/completions", httplib::Headers(), R"({"prompt":" one","stream":true,"max_tokens":60})", "application/json", [&](const char *, size_t size) { return (got += size) < 300; });
    CHECK(got > 0);
    std::vector<std::thread> clients;
    std::atomic<int>         answered{ 0 };
    for (int i = 0; i < 3; ++i) {
        clients.emplace_back([&] {
            httplib::Client one("127.0.0.1", port);
            one.set_bearer_token_auth("secret");
            const auto result = one.Post("/v1/completions", R"({"prompt":" one","max_tokens":2})", "application/json");
            answered += result && result->status == 200;
        });
    }
    for (auto & c : clients) c.join();
    CHECK(answered == 3 && runs - before < 50);

    // The end of the server ends what is being made.
    std::thread end([&] { leaving.Post("/v1/completions", R"({"prompt":" one","max_tokens":60})", "application/json"); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto start = std::chrono::steady_clock::now();
    server.stop();
    running.join();
    end.join();
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
}

} // namespace

int main() {
    const TempDir dir;
    test_requests();
    test_media();
    test_responses();
    test_speech(dir.path);
    test_http(dir.path);
    std::puts("ok");
}
