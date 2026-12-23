#include "openai_format.h"

#include "media.h"
#include "pipeline/speech/transcript.h"

#ifdef TFCPP_SERVE_GRAMMAR
#include "transformers/grammar.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <unordered_map>

namespace transformers::serve {

namespace {

[[noreturn]] void refuse(const std::string & message) { throw ApiError(400, message); }

// The value of a field, or null when it is absent
const Json * find(const Json & object, const char * key) {
    const auto it = object.find(key);
    return it == object.end() || it->is_null() ? nullptr : &*it;
}

double number(const Json & value, const char * key, double least, double most) {
    if (!value.is_number()) refuse(std::string("'") + key + "' must be a number");
    const double x = value.get<double>();
    if (!(x >= least && x <= most)) refuse(std::string("'") + key + "' is out of range");
    return x;
}

size_t count(const Json & value, const char * key, size_t least = 0) {
    if (!value.is_number_integer()) refuse(std::string("'") + key + "' must be a whole number");
    const double x = value.get<double>();
    if (x < static_cast<double>(least) || x > 1e9) refuse(std::string("'") + key + "' is out of range");
    return static_cast<size_t>(x);
}

const std::string & text(const Json & value, const char * key) {
    if (!value.is_string()) refuse(std::string("'") + key + "' must be a string");
    return value.get_ref<const std::string &>();
}

// frequency_penalty and presence_penalty of OpenAI: by how often a token is in the answer so far
class OccurrencePenalty final : public LogitsProcessor {
public:
    OccurrencePenalty(size_t prompt, double frequency, double presence) : next_(prompt), frequency_(frequency), presence_(presence) {}

    void process(const std::vector<int64_t> & ids, float * logits, size_t size) override {
        for (; next_ < ids.size(); ++next_) ++counts_[ids[next_]];
        for (const auto & [id, times] : counts_) {
            if (id >= 0 && static_cast<size_t>(id) < size) logits[id] -= static_cast<float>(presence_ + frequency_ * static_cast<double>(times));
        }
    }

private:
    size_t                              next_;
    double                              frequency_, presence_;
    std::unordered_map<int64_t, size_t> counts_;
};

void read_generation(const Json & request, size_t default_max_tokens, TextGeneration::Options & o) {
    for (const char * key : { "logprobs", "top_logprobs", "echo", "suffix", "functions", "function_call", "audio" }) {
        const Json * value = find(request, key);
        if (value && *value != false && *value != 0) refuse(std::string("'") + key + "' is not supported");
    }
    for (const char * key : { "n", "best_of" }) {
        const Json * value = find(request, key);
        if (value && *value != 1) refuse(std::string("'") + key + "' can only be 1");
    }
    o.max_new_tokens = default_max_tokens;
    for (const char * key : { "max_tokens", "max_completion_tokens" }) {
        if (const Json * value = find(request, key)) o.max_new_tokens = count(*value, key, 1);
    }
    if (const Json * value = find(request, "temperature")) {
        const double temperature = number(*value, "temperature", 0, 100);
        o.do_sample              = temperature > 0;
        if (temperature > 0) o.temperature = temperature;
    }
    if (const Json * value = find(request, "top_p")) o.top_p = number(*value, "top_p", 0, 1);
    if (const Json * value = find(request, "min_p")) o.min_p = number(*value, "min_p", 0, 1);
    if (const Json * value = find(request, "top_k")) o.top_k = value->is_number_integer() && *value == -1 ? 0 : count(*value, "top_k"); // -1 is "all" for other servers
    if (const Json * value = find(request, "repetition_penalty")) o.repetition_penalty = number(*value, "repetition_penalty", 0.01, 100);
    if (const Json * value = find(request, "seed")) {
        if (!value->is_number_integer()) refuse("'seed' must be a whole number");
        o.seed = value->is_number_unsigned() ? value->get<uint64_t>() : static_cast<uint64_t>(value->get<int64_t>());
    }
    if (const Json * value = find(request, "stop")) {
        if (value->is_string()) o.stop_strings.push_back(value->get<std::string>());
        else if (value->is_array()) {
            for (const auto & one : *value) o.stop_strings.push_back(text(one, "stop"));
        } else refuse("'stop' must be a string or an array of strings");
        if (std::count(o.stop_strings.begin(), o.stop_strings.end(), "")) refuse("'stop' has an empty string");
    }
    if (const Json * value = find(request, "logit_bias")) {
        if (!value->is_object()) refuse("'logit_bias' must be an object");
        o.sequence_bias.emplace();
        for (const auto & [id, bias] : value->items()) {
            if (id.empty() || id.size() > 9 || id.find_first_not_of("0123456789") != std::string::npos) refuse("the keys of 'logit_bias' must be ids of tokens");
            o.sequence_bias->push_back({ { std::stoll(id) }, number(bias, "logit_bias", -100, 100) });
        }
    }
    double frequency = 0, presence = 0;
    if (const Json * value = find(request, "frequency_penalty")) frequency = number(*value, "frequency_penalty", -2, 2);
    if (const Json * value = find(request, "presence_penalty")) presence = number(*value, "presence_penalty", -2, 2);
    if (frequency != 0 || presence != 0) {
        o.logits_processors.push_back([=](const GenerationContext & context) { return std::make_shared<OccurrencePenalty>(context.prompt.size(), frequency, presence); });
    }
}

// True when the text has to be of some form.
bool read_response_format(const Json & request, TextGeneration::Options & o) {
    const Json * format = find(request, "response_format");
    if (!format) return false;
    const std::string type = format->is_object() ? format->value("type", "") : "";
    if (type == "text") return false;
    if (type != "json_object" && type != "json_schema") refuse("the type of 'response_format' must be text, json_object or json_schema");
#ifdef TFCPP_SERVE_GRAMMAR
    if (type == "json_object") {
        o.logits_processors.push_back(json_object());
        return true;
    }
    const Json * wrapper = find(*format, "json_schema");
    const Json * schema  = wrapper && wrapper->is_object() ? find(*wrapper, "schema") : nullptr;
    if (!schema || !schema->is_object()) refuse("'response_format' has no json_schema.schema");
    o.logits_processors.push_back(json_schema(schema->dump()));
    return true;
#else
    (void) o;
    refuse("this build has no structured output (TFCPP_GRAMMAR)");
#endif
}

// The bytes of a "data:image/png;base64,..." address
std::string data_of(const std::string & url) {
    const size_t comma = url.find(',');
    if (url.compare(0, 5, "data:") != 0 || comma == std::string::npos) refuse("images and audio must be sent as data: URLs; the server does not fetch others");
    if (comma < 12 || url.compare(comma - 7, 7, ";base64") != 0) refuse("a data: URL must be in base64");
    return decode_base64(std::string_view(url).substr(comma + 1));
}

// Reads a part of a message with an image or audio into the input, and returns what the template sees of it.
Json read_part(const Json & part, const std::string & type, ImageTextToText::Input & input, const std::function<int()> & sampling_rate) {
    if (type == "image_url" || type == "audio_url") {
        const Json value = part.value(type, Json());
        const std::string file = data_of(text(value.is_object() ? value.value("url", Json()) : value, "url"));
        if (type == "image_url") input.images.push_back(decode_image(file));
        else input.audios.push_back(decode_audio(file, sampling_rate()));
        return { { "type", type == "image_url" ? "image" : "audio" } };
    }
    if (type == "input_audio") {
        input.audios.push_back(decode_audio(decode_base64(text(part.value(type, Json::object()).value("data", Json()), "data")), sampling_rate()));
        return { { "type", "audio" } };
    }
    refuse("the content of a message can have parts of type text, image_url and input_audio, not '" + type + "'");
}

// Chat templates want text where OpenAI also has parts, and objects where it has JSON in a string.
Json read_messages(const Json & messages, ImageTextToText::Input & input, const std::function<int()> & sampling_rate) {
    if (!messages.is_array() || messages.empty()) refuse("'messages' must be an array with at least one message");
    Json                               out = Json::array();
    std::map<std::string, std::string> called; // id -> name of the function
    for (Json message : messages) {
        if (!message.is_object()) refuse("a message must be an object");
        std::string role = text(message.value("role", Json()), "role");
        if (role == "developer") message["role"] = role = "system";
        const Json content = message.value("content", Json());
        if (content.is_array()) {
            std::string all;
            Json        parts = Json::array();
            bool        only_text = true;
            for (const auto & part : content) {
                const std::string type = part.is_object() ? part.value("type", "") : "";
                if (type == "text") {
                    all += text(part.value("text", Json()), "text");
                    parts.push_back({ { "type", "text" }, { "text", part["text"] } });
                } else {
                    only_text = false;
                    parts.push_back(read_part(part, type, input, sampling_rate));
                }
            }
            message["content"] = only_text ? Json(std::move(all)) : std::move(parts); // not all templates know parts
        } else if (content.is_null()) {
            message["content"] = "";
        } else {
            text(content, "content");
        }
        if (const Json * calls = find(message, "tool_calls")) {
            if (!calls->is_array()) refuse("'tool_calls' must be an array");
            for (auto & call : message["tool_calls"]) {
                if (!call.is_object() || !call.contains("function") || !call["function"].is_object()) refuse("a tool call must have a function");
                Json & function = call["function"];
                called[call.value("id", "")] = text(function.value("name", Json()), "name");
                if (function.contains("arguments") && function["arguments"].is_string()) {
                    const std::string & given = function["arguments"].get_ref<const std::string &>();
                    Json                value = given.empty() ? Json::object() : Json::parse(given, nullptr, false);
                    if (value.is_discarded()) refuse("the arguments of the call of '" + function["name"].get<std::string>() + "' are not valid JSON");
                    function["arguments"] = std::move(value);
                }
            }
        } else {
            message.erase("tool_calls");
        }
        if (role == "tool" && !message.contains("name")) {
            const auto name = called.find(message.value("tool_call_id", ""));
            if (name != called.end()) message["name"] = name->second; // some templates write it
        }
        out.push_back(std::move(message));
    }
    return out;
}

const char kSpace[] = " \t\r\n";

Json without_leading_space(const Json & text) {
    if (!text.is_string()) return text;
    const auto & s = text.get_ref<const std::string &>();
    return s.substr(std::min(s.find_first_not_of(kSpace), s.size()));
}

} // namespace

std::string ShownText::add(const std::string & text) {
    held_ += text;
    if (!begun_) held_.erase(0, std::min(held_.find_first_not_of(kSpace), held_.size()));
    if (held_.empty()) return {};
    begun_           = true;
    const size_t end = held_.find_last_not_of(kSpace) + 1;
    std::string  out = held_.substr(0, end);
    held_.erase(0, end);
    return out;
}

std::string ShownText::finish(const Json & whole) {
    const std::string text  = whole.is_string() ? whole.get<std::string>() : "";
    const bool        keeps = begun_ && !held_.empty() && text.size() >= held_.size() && text.compare(text.size() - held_.size(), held_.size(), held_) == 0;
    std::string       out   = keeps ? held_ : "";
    held_.clear();
    return out;
}

Json parse_request(const std::string & body) {
    bool deep = false;
    Json out  = Json::parse(body, [&](int depth, Json::parse_event_t, Json &) {
        deep |= depth > 100;
        return !deep;
    }, false);
    if (deep) refuse("the request is nested too deeply");
    if (!out.is_object()) refuse("the request must be a JSON object");
    return out;
}

ChatRequest read_chat(const Json & request, size_t default_max_tokens, const std::function<int()> & sampling_rate) {
    ChatRequest out{ { std::string(), {}, {} }, {} };
    read_generation(request, default_max_tokens, out.options);
    const bool formatted = read_response_format(request, out.options);

    ChatOptions chat;
    const Json * tools  = find(request, "tools");
    const Json * choice = find(request, "tool_choice");
    if (tools && !tools->is_array()) refuse("'tools' must be an array");
    if (choice && *choice != "auto" && *choice != "none") refuse("'tool_choice' can only be auto or none");
    if (tools && !tools->empty() && !(choice && *choice == "none")) {
        for (const auto & tool : *tools) {
            if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object()) refuse("a tool must be a function");
        }
        chat.tools = tools->dump();
    }

    Json variables = Json::object();
    if (const Json * effort = find(request, "reasoning_effort")) {
        variables["reasoning_effort"] = text(*effort, "reasoning_effort");
        if (*effort == "none") variables["enable_thinking"] = false;
    }
    if (formatted) variables["enable_thinking"] = false; // the format is that of all the text, so there is no place for thoughts
    if (const Json * given = find(request, "chat_template_kwargs")) {
        if (!given->is_object()) refuse("'chat_template_kwargs' must be an object");
        variables.update(*given);
    }
    if (!variables.empty()) chat.variables = variables.dump();
    const Json messages = read_messages(request.value("messages", Json()), out.input, sampling_rate);
    out.input.prompt    = Prompt::chat(messages.dump(), std::move(chat));
    return out;
}

CompletionRequest read_completion(const Json & request, size_t default_max_tokens) {
    CompletionRequest out;
    read_generation(request, default_max_tokens, out.options);
    read_response_format(request, out.options);
    Json prompt = request.value("prompt", Json());
    if (prompt.is_array() && prompt.size() == 1) prompt = Json(prompt[0]);
    if (!prompt.is_string()) refuse("'prompt' must be one string");
    out.prompt = prompt.get<std::string>();
    return out;
}

EmbeddingRequest read_embedding(const Json & request) {
    EmbeddingRequest out;
    const Json       input = request.value("input", Json());
    for (const auto & one : input.is_array() ? input : Json::array({ input })) {
        if (!one.is_string()) refuse("'input' must be a string or an array of strings");
        out.texts.push_back(one.get<std::string>());
        if (out.texts.back().empty()) refuse("'input' has an empty string");
    }
    if (out.texts.empty() || out.texts.size() > 2048) refuse("'input' must have from 1 to 2048 texts");
    if (const Json * format = find(request, "encoding_format")) {
        if (*format != "float" && *format != "base64") refuse("'encoding_format' must be float or base64");
        out.base64 = *format == "base64";
    }
    if (const Json * value = find(request, "dimensions")) out.dimensions = count(*value, "dimensions", 1);
    return out;
}

Json embedding_json(const float * values, size_t size, const EmbeddingRequest & request) {
    std::vector<float> out(values, values + size);
    if (request.dimensions) {
        if (request.dimensions > size) refuse("the model makes vectors of " + std::to_string(size) + " dimensions");
        out.resize(request.dimensions);
        double sum = 0;
        for (const float x : out) sum += static_cast<double>(x) * x;
        for (float & x : out) x = static_cast<float>(x / std::max(std::sqrt(sum), 1e-12));
    }
    if (!request.base64) return out;
    return encode_base64({ reinterpret_cast<const char *>(out.data()), out.size() * sizeof(float) }); // little endian, as all supported platforms are
}

TranscriptionRequest read_transcription(const Form & form, bool translate) {
    TranscriptionRequest out;
    const auto           get = [&](const char * key) {
        const auto it = form.find(key);
        return it == form.end() ? std::string() : it->second;
    };
    using Format = TranscriptionRequest::Format;
    static const std::map<std::string, Format> formats{ { "", Format::json }, { "json", Format::json }, { "text", Format::text }, { "srt", Format::srt }, { "vtt", Format::vtt }, { "verbose_json", Format::verbose_json } };
    const auto format = formats.find(get("response_format"));
    if (format == formats.end()) refuse("'response_format' must be json, text, srt, vtt or verbose_json");
    out.format = format->second;
    for (const char * key : { "prompt", "include[]", "chunking_strategy", "known_speaker_names[]" }) {
        const std::string value = get(key);
        if (!value.empty() && value != "auto") refuse(std::string("'") + key + "' is not supported");
    }
    for (const char * key : { "timestamp_granularities[]", "timestamp_granularities" }) {
        const auto range = form.equal_range(key);
        for (auto it = range.first; it != range.second; ++it) {
            if (it->second != "word" && it->second != "segment") refuse("'timestamp_granularities' must have word or segment");
            (it->second == "word" ? out.words : out.segments) = true;
        }
    }
    if ((out.words || out.segments) && out.format != Format::verbose_json) refuse("'timestamp_granularities' needs the response_format verbose_json");
    if (!out.words) out.segments = true;
    out.stream = get("stream") == "true";
    if (out.stream && out.format != Format::json && out.format != Format::text) refuse("only the response_format json or text can be streamed");

    using Timestamps       = AutomaticSpeechRecognition::Timestamps;
    out.options.timestamps = out.words ? Timestamps::word : out.format == Format::json || out.format == Format::text ? Timestamps::none : Timestamps::segment;
    out.options.language   = get("language");
    if (translate) out.options.task = "translate";
    if (const std::string temperature = get("temperature"); !temperature.empty()) {
        const double value    = number(Json::parse(temperature), "temperature", 0, 100);
        out.options.do_sample = value > 0;
        if (value > 0) out.options.temperature = value;
    }
    return out;
}

std::string subtitles(const std::vector<AutomaticSpeechRecognition::Chunk> & segments, bool vtt) {
    const auto time = [&](double seconds) {
        const auto ms = static_cast<long long>(std::llround(std::max(0.0, seconds) * 1000));
        char       out[40];
        std::snprintf(out, sizeof out, "%02lld:%02lld:%02lld%c%03lld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, vtt ? '.' : ',', ms % 1000);
        return std::string(out);
    };
    std::string out = vtt ? "WEBVTT\n\n" : "";
    size_t      number = 0;
    for (const auto & s : segments) {
        if (!vtt) out += std::to_string(++number) + "\n";
        out += time(s.start) + " --> " + time(s.end) + "\n" + without_leading_space(s.text).get<std::string>() + "\n\n";
    }
    return out;
}

Json transcription_json(const TranscriptionRequest & request, const AutomaticSpeechRecognition::Output & output, double seconds) {
    Json out{ { "text", output.text } };
    if (request.format != TranscriptionRequest::Format::verbose_json) return out;
    out["task"]     = request.options.task.empty() ? "transcribe" : request.options.task;
    out["language"] = output.language;
    out["duration"] = seconds;
    if (request.words) {
        out["words"] = Json::array();
        for (const auto & w : output.chunks) out["words"].push_back({ { "word", without_leading_space(w.text) }, { "start", w.start }, { "end", w.end } });
    }
    if (request.segments) {
        out["segments"]     = Json::array();
        const auto segments = request.words ? speech::segments_of(output.chunks) : output.chunks;
        for (size_t i = 0; i < segments.size(); ++i) out["segments"].push_back({ { "id", i }, { "start", segments[i].start }, { "end", segments[i].end }, { "text", segments[i].text } });
    }
    return out;
}

SpeechRequest read_speech(const Json & request) {
    SpeechRequest out;
    out.text = text(request.value("input", Json()), "input");
    if (out.text.find_first_not_of(kSpace) == std::string::npos) refuse("'input' has no text");
    if (out.text.size() > 100000) refuse("'input' is too long");
    if (const Json * voice = find(request, "voice")) out.voice = text(voice->is_object() ? voice->value("id", Json()) : *voice, "voice");
    if (const Json * language = find(request, "language")) out.language = text(*language, "language");
    if (const Json * format = find(request, "response_format")) {
        if (*format != "wav" && *format != "pcm") refuse("'response_format' can only be wav or pcm");
        out.pcm = *format == "pcm";
    }
    if (const Json * given = find(request, "instructions"); given && *given != "") refuse("'instructions' is not supported");
    if (const Json * given = find(request, "stream_format"); given && *given != "audio") refuse("'stream_format' can only be audio");
    if (const Json * speed = find(request, "speed")) out.options.speed = number(*speed, "speed", 0.25, 4);
    if (const Json * seed = find(request, "seed")) out.options.seed = count(*seed, "seed");
    return out;
}

bool wants_stream(const Json & request) {
    const Json * stream = find(request, "stream");
    if (stream && !stream->is_boolean()) refuse("'stream' must be true or false");
    return stream && *stream == true;
}

bool wants_usage(const Json & request) {
    const Json * options = find(request, "stream_options");
    return options && options->is_object() && options->value("include_usage", Json()) == true;
}

Json tool_call_json(const Json & call, size_t index, bool in_stream) {
    const Json function = call.value("function", Json::object());
    Json       out      = Json::object();
    if (in_stream) out["index"] = index;
    const Json id = call.value("id", Json());
    out["id"]       = id.is_string() && !id.get_ref<const std::string &>().empty() ? id : Json(new_id("call_"));
    out["type"]     = "function";
    const Json arguments = function.value("arguments", Json::object());
    out["function"] = { { "name", function.value("name", Json("")) }, { "arguments", arguments.is_string() ? arguments : Json(arguments.dump()) } };
    return out;
}

Json message_json(const TextGeneration::Output & output, bool & has_calls) {
    const Json message   = Json::parse(output.message);
    const Json content   = without_leading_space(message.value("content", Json()));
    const Json reasoning = without_leading_space(message.value("reasoning_content", Json()));
    const Json calls     = message.value("tool_calls", Json::array());
    has_calls            = calls.is_array() && !calls.empty();
    Json out{ { "role", "assistant" }, { "content", content } };
    if (!reasoning.is_null() && reasoning != "") out["reasoning_content"] = reasoning;
    if (has_calls) {
        for (size_t i = 0; i < calls.size(); ++i) out["tool_calls"].push_back(tool_call_json(calls[i], i, false));
    }
    // A call that cannot be read is still of use as text.
    if (!output.message_error.empty() && !has_calls && content.is_null()) out["content"] = without_leading_space(output.text);
    else if (content.is_null() && !has_calls) out["content"] = "";
    return out;
}

Json usage_json(const TextGeneration::Output & output, size_t cached_tokens) {
    return { { "prompt_tokens", output.prompt_tokens },
             { "completion_tokens", output.ids.size() },
             { "total_tokens", output.prompt_tokens + output.ids.size() },
             { "prompt_tokens_details", { { "cached_tokens", cached_tokens } } } };
}

const char * finish_reason(FinishReason reason, bool has_calls) {
    if (reason == FinishReason::length) return "length";
    return has_calls ? "tool_calls" : "stop";
}

std::string new_id(const char * prefix) {
    std::random_device random; // not to be guessed, as who knows the id of a response can read it
    std::string        out = prefix;
    for (int i = 0; i < 24; ++i) out += "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"[random() % 62];
    return out;
}

} // namespace transformers::serve
