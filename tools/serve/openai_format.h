#pragma once

#include "api_error.h"
#include "transformers/tasks.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

// The requests and answers of the API of OpenAI, as options and outputs of the pipelines, and back.
namespace transformers::serve {

// Parses a request; what is nested too deeply for the code that reads it is refused.
Json parse_request(const std::string & body);

struct ChatRequest {
    ImageTextToText::Input  input;
    TextGeneration::Options options;
};
// `sampling_rate` returns that of the audio that the model takes. It is only called when there is audio.
ChatRequest read_chat(const Json & request, size_t default_max_tokens, const std::function<int()> & sampling_rate);

struct CompletionRequest {
    std::string             prompt;
    TextGeneration::Options options;
};
CompletionRequest read_completion(const Json & request, size_t default_max_tokens);

struct EmbeddingRequest {
    std::vector<std::string> texts;
    bool                     base64     = false;
    size_t                   dimensions = 0; // 0: all
};
EmbeddingRequest read_embedding(const Json & request);
Json             embedding_json(const float * values, size_t size, const EmbeddingRequest & request); // shortened, as numbers or base64

// Fields of a form, as a client sends them with a file: of the fields that can be there several times, all
using Form = std::multimap<std::string, std::string>;

struct TranscriptionRequest {
    enum class Format { json, text, srt, vtt, verbose_json };
    Format                              format = Format::json;
    bool                                words = false, segments = false; // in verbose_json
    bool                                stream = false;
    AutomaticSpeechRecognition::Options options;
};
TranscriptionRequest read_transcription(const Form & form, bool translate);
std::string          subtitles(const std::vector<AutomaticSpeechRecognition::Chunk> & segments, bool vtt); // SRT or WebVTT
Json                 transcription_json(const TranscriptionRequest & request, const AutomaticSpeechRecognition::Output & output, double seconds);

struct SpeechRequest {
    std::string          text, voice, language;
    bool                 pcm = false; // or WAV
    TextToAudio::Options options;
};
SpeechRequest read_speech(const Json & request);

bool wants_stream(const Json & request);
bool wants_usage(const Json & request); // at the end of a stream

// The text of a field without the space before it, which models often write after their thoughts. That at the end waits until more
// text comes, because the whole message may leave it out.
class ShownText {
public:
    std::string add(const std::string & text);
    std::string finish(const Json & whole); // what is left of it

    bool empty() const { return !begun_; }

private:
    std::string held_;
    bool        begun_ = false;
};

// `index`: among the calls of the message
Json        tool_call_json(const Json & call, size_t index, bool in_stream);
Json        message_json(const TextGeneration::Output & output, bool & has_calls);
Json        usage_json(const TextGeneration::Output & output, size_t cached_tokens);
const char * finish_reason(FinishReason reason, bool has_calls);

std::string new_id(const char * prefix); // "chatcmpl-..."

} // namespace transformers::serve
