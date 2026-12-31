#pragma once

#include "transformers/generation.h"
#include "transformers/processor.h"
#include "transformers/response_parser.h"
#include "transformers/stop.h"
#include "transformers/tokenizer.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/// @file
/// The contract of each task: what goes in, what comes out, and the options of one call. It is the
/// same for every model, so that changing the model does not change the calling code. A task is a
/// struct with `name`, `Input`, `Options` and `Output`.
namespace transformers {

struct Label {
    std::string label;
    float       score = 0;
};

struct FeatureExtraction {
    static constexpr const char * name = "feature-extraction";

    enum class Pooling { none, mean, cls, last_token };

    using Input = TextInput;
    struct Options {
        Pooling pooling   = Pooling::none; ///< without effect on a model that does it itself, and has one vector for a text
        bool    normalize = false; ///< to unit length
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = Tensor; ///< float32 [size], or [tokens, size] without pooling
};

/// Finds names and other things in a text.
struct TokenClassification {
    static constexpr const char * name = "token-classification"; ///< also called "ner"

    /// How tokens become entities. Labels such as B-PER and I-PER say where one begins and goes on.
    enum class Aggregation {
        none,    ///< one entity for each token
        simple,  ///< tokens that follow each other with the same label
        first,   ///< the same, where the first token of a word decides for all of it
        average, ///< where the average of its tokens decides
        max,     ///< where the token with the highest score decides
    };
    struct Entity {
        std::string label;
        float       score = 0;
        std::string word; ///< as the tokenizer writes it
        size_t      start = 0, end = 0; ///< in the text, in bytes
    };

    using Input = std::string;
    struct Options {
        Aggregation              aggregation   = Aggregation::none;
        std::vector<std::string> ignore_labels = { "O" };
        size_t                   stride        = 64; ///< text that is too long for the model is split, with so many tokens in both parts
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Entity>; ///< in the order of the text
};

/// Finds the part of a text that answers a question.
struct QuestionAnswering {
    static constexpr const char * name = "question-answering";

    struct Input {
        std::string question, context;
    };
    struct Options {
        size_t top_k             = 1;
        size_t max_answer_length = 15;    ///< in tokens
        bool   impossible_answer = false; ///< an answer without text can win, for models that know when there is none
        bool   align_to_words    = true;  ///< answers begin and end with a word
        size_t max_length        = 384;   ///< a longer context is split into parts of so many tokens, with the question
        size_t stride            = 128;   ///< how many of them are also in the next part
        StopToken stop; ///< ends the run early (stop.h)
    };
    struct Answer {
        std::string text;
        float       score = 0;
        size_t      start = 0, end = 0; ///< in the context, in bytes
    };
    using Output = std::vector<Answer>; ///< best first
};

/// Says what could be in the place of the mask token, such as [MASK].
struct FillMask {
    static constexpr const char * name = "fill-mask";

    using Input = std::string;
    struct Options {
        size_t                   top_k = 5;
        std::vector<std::string> targets; ///< the only words to choose from; empty: all. The first token of each counts
        StopToken stop; ///< ends the run early (stop.h)
    };
    struct Candidate {
        int64_t     id;
        std::string token;
        float       score = 0;
        std::string text; ///< all of it, with this token
    };
    using Output = std::vector<std::vector<Candidate>>; ///< for each mask, best first
};

/// Which one of some labels fits a text, by a model that says whether one sentence follows from another.
struct ZeroShotClassification {
    static constexpr const char * name = "zero-shot-classification";

    using Input = std::string;
    struct Options {
        std::vector<std::string> labels;
        std::string              hypothesis_template = "This example is {}.";
        bool                     multi_label         = false; ///< each label is right or wrong by itself
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Label>; ///< best first
};

struct TextClassification {
    static constexpr const char * name = "text-classification";

    using Input = TextInput;
    struct Options {
        size_t top_k = 1; ///< 0: all labels
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Label>; ///< best first
};

/// A text to continue, or a chat to answer.
struct Prompt {
    Prompt(std::string text) : text(std::move(text)) {}
    Prompt(const char * text) : text(text) {}

    /// `messages` is a JSON array, for example [{"role": "user", "content": "Hello"}]. It becomes text by the
    /// chat template of the model. ChatOptions::add_generation_prompt is on, unless the final message continues.
    static Prompt chat(std::string messages, ChatOptions options = {}) {
        Prompt p(std::move(messages));
        p.chat_options = std::move(options);
        return p;
    }

    std::string                text; ///< or messages
    std::optional<ChatOptions> chat_options;
};

struct TextGeneration {
    static constexpr const char * name = "text-generation";

    struct Token {
        size_t      input; ///< which one of the inputs it belongs to
        int64_t     id;
        std::string text; ///< that is new; can be empty, for example when a character is not complete yet
    };

    using Input = Prompt;
    struct Options : GenerationOptions {
        std::vector<std::string>            stop_strings; ///< each one ends the text, and is not part of it
        std::function<bool(const Token &)>  on_token;     ///< called as the text is made; false ends this output
        std::shared_ptr<DecoderCache>       cache;        ///< for a single input: kept for the next call

        /// For chats: what happens in the message as it is written, such as its reasoning, its text and calls of tools; false
        /// ends this output.
        std::function<bool(size_t input, const ResponseEvent &)> on_event;
        std::string response_template; ///< how to read the message (response_parser.h), as JSON; empty: as the model says
    };
    struct Output {
        std::string          text; ///< that is new
        std::vector<int64_t> ids;
        size_t               prompt_tokens = 0;
        FinishReason         finish        = FinishReason::length;

        /// For chats: the message as a JSON object, to be added to the chat. It has "role" and, if there is any, "content",
        /// "reasoning_content" and "tool_calls". For models without a response template all is content. When the message continues
        /// the last one, it is the whole message.
        std::string message;
        std::string message_error; ///< why a part of the text is not in the message, such as a call that is cut off; usually empty
    };
};

/// Like text generation, but the prompt can have images and audio. In a chat, a part of a message such as
/// {"type": "image"} or {"type": "audio"} stands for each of them; in a text, the token that the model has for that, such as
/// "<image>".
struct ImageTextToText {
    static constexpr const char * name = "image-text-to-text";

    struct Input {
        Prompt             prompt;
        std::vector<Image> images; ///< in the order of the prompt
        std::vector<Audio> audios;
    };
    using Options = TextGeneration::Options;
    struct Output : TextGeneration::Output {
        std::vector<ImageRegion> regions; ///< of the first image, for models that have tokens for places, such as Florence-2
    };
};

struct AudioTextToText : ImageTextToText {
    static constexpr const char * name = "audio-text-to-text";
};

enum class Modality { text, image, audio };

/// Takes any mix of text, images and audio, and answers with text, or with an image or audio if the model can. For text this is the
/// same as image-text-to-text.
struct AnyToAny {
    static constexpr const char * name = "any-to-any";

    using Input = ImageTextToText::Input;
    struct Options : TextGeneration::Options {
        /// What to make: `generation_mode` of transformers. For others than text, the options that are about text do not count:
        /// stop strings, callbacks, the cache and the response template.
        Modality output = Modality::text;
    };
    /// `text` can also come with the others, for models that write along.
    struct Output : ImageTextToText::Output {
        std::vector<Image>   images;
        std::optional<Audio> audio;
    };
};

/// Makes a text of a text, as the model was trained to do.
struct Text2TextGeneration {
    static constexpr const char * name = "text2text-generation";

    using Input = std::string;
    struct Options : GenerationOptions {
        /// Called with each part of the text of an input as it is made; false ends this output.
        std::function<bool(size_t input, const std::string & text)> on_text;
    };
    struct Output {
        std::string          text;
        std::vector<int64_t> ids;
        FinishReason         finish = FinishReason::stop;
    };
};

struct Summarization : Text2TextGeneration {
    static constexpr const char * name = "summarization";
};

struct Translation : Text2TextGeneration {
    static constexpr const char * name = "translation";

    /// As the model writes them, such as "en", "en_XX" or "eng_Latn". For models that know more than one; those that begin
    /// with the language of the text have a default for it.
    struct Options : Text2TextGeneration::Options {
        std::string source_language;
        std::string target_language;
    };
};

struct AutomaticSpeechRecognition {
    static constexpr const char * name = "automatic-speech-recognition";

    enum class Timestamps { none, segment, word };

    /// A part of the text, with the spaces around it, so that all of them together are the text.
    struct Chunk {
        std::string text;
        double      start = 0; ///< in seconds
        double      end   = 0;
    };

    using Input = Audio; ///< of any length
    /// Those of GenerationOptions are for models that generate text, such as Whisper. Transducers have num_beams too.
    struct Options : GenerationOptions {
        /// A code or an English name, such as "en" or "english", for models that have a choice. Empty: the model
        /// finds out.
        std::string language;
        std::string task; ///< "transcribe", or "translate" to English
        Timestamps  timestamps = Timestamps::none;

        /// Names and other words that are likely, written as they should be. Each of their tokens gets `hotwords_score`
        /// more, as a logarithm of the probability, but only when the whole phrase follows. What a model has no letters
        /// for has no effect. Transducers need a beam search for this, with 4 beams if num_beams is not set. Not for
        /// CTC models. With a high score, models that generate text may repeat the words.
        std::vector<std::string> hotwords;
        double                   hotwords_score = 1.5;

        /// Long audio is split into windows of this length, which overlap by the stride on both sides. 0: what
        /// suits the model. Whisper then begins each window where the last segment ended, which is more accurate.
        double                chunk_length_s = 0;
        std::optional<double> stride_length_s; ///< not set: what suits the model

        /// Called with each part of the text of an input as soon as it is certain; false ends this output.
        std::function<bool(size_t input, const std::string & text)> on_text;
    };
    struct Output {
        std::string        text;
        std::vector<Chunk> chunks;   ///< with timestamps
        std::string        language; ///< a code, for models that know it
        FinishReason       finish = FinishReason::stop; ///< length: a part of the audio has more text than the model can generate
    };
};

/// Where someone speaks: in a whole recording with run(), or while the audio is still coming with stream():
///
/// ```cpp
/// auto listen = detect->stream(16000, options);
/// for (auto & event : listen->push(samples, count)) ... // from the microphone, in parts of any length
/// ```
struct VoiceActivityDetection {
    static constexpr const char * name = "voice-activity-detection";

    struct Segment {
        double start = 0; ///< in seconds
        double end   = 0;
    };

    using Input = Audio;
    struct Options {
        float  threshold            = 0.5f;  ///< of the probability of speech
        double min_speech_duration  = 0.25;  ///< in seconds; shorter ones are left out
        double min_silence_duration = 0.1;   ///< shorter ones do not end a segment
        double max_speech_duration  = 30;    ///< longer ones are divided
        double speech_pad           = 0.03;  ///< added on both sides, but never into the next segment
        StopToken stop; ///< ends the run early (stop.h)
    };
    struct Output {
        std::vector<Segment> segments;
        std::vector<float>   probabilities;    ///< of each frame
        double               frame_length = 0; ///< in seconds
    };

    /// One audio that is still coming, with the memory that the model has of it. A pipeline can have many at the same time;
    /// they and run() do not change each other, and each can be on a thread of its own. It can outlive the pipeline.
    class Stream {
    public:
        struct Event {
            enum class Type {
                start,  ///< someone has spoken for min_speech_duration
                speech, ///< and goes on, or is silent for less than min_silence_duration; one for each frame
                end,    ///< also after max_speech_duration
            };
            Type  type;
            float probability = 0; ///< of the last frame

            /// The audio since the last event. That of `start` begins speech_pad before the speech, so all until `end`
            /// together is what to transcribe.
            std::vector<float> samples;

            Segment segment; ///< of `start`: where the samples begin and end; of `end`: the whole segment
        };

        virtual ~Stream() = default;

        /// What happened in the frames that are complete now. The rest waits for more audio.
        virtual std::vector<Event> push(const float * samples, size_t count) = 0;
        std::vector<Event>         push(const std::vector<float> & samples) { return push(samples.data(), samples.size()); }
        std::vector<Event>         push(const int16_t * samples, size_t count); ///< as microphones give them

        /// The audio is over: also looks at what is left, and ends the speech. Then it is ready for another audio.
        virtual std::vector<Event> finish() = 0;

        virtual void reset() = 0; ///< forgets everything, for another audio

        virtual void set_options(const Options & options) = 0; ///< from the next frame on

        virtual bool   speaking() const    = 0; ///< between `start` and `end`
        virtual double time() const        = 0; ///< how much it has looked at, in seconds
        virtual float  probability() const = 0; ///< of the last frame, also when nothing happened
    };
};

struct AudioClassification {
    static constexpr const char * name = "audio-classification";

    using Input = Audio;
    struct Options {
        size_t top_k       = 5;     ///< 0: all labels
        bool   multi_label = false; ///< each label has a score of its own, else they add up to 1
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Label>; ///< best first
};

struct ZeroShotAudioClassification {
    static constexpr const char * name = "zero-shot-audio-classification";

    using Input = Audio;
    struct Options {
        std::vector<std::string> labels;
        std::string              hypothesis_template = "This is a sound of {}.";
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Label>; ///< best first
};

/// Answers typed questions about a text, or any JSON value, with probabilities: as the System One API does.
struct Decision {
    static constexpr const char * name = "decision";

    using Json = nlohmann::ordered_json; ///< keeps the order of the keys, which the model sees
    enum class Type {
        choice, ///< one of the options
        score,  ///< a level; the options are descriptions of them, from the lowest on
        noul,   ///< no or yes: the options are "false" and "true", in this order
    };
    struct Option {
        std::string                key; ///< levels have their number
        std::optional<std::string> description;
    };
    struct Question {
        std::string         name;
        Type                type = Type::choice;
        Json                instructions; ///< a text, or any other value
        std::vector<Option> options;
    };
    struct Input {
        Json                  state; ///< what the questions are about: a text, or any other value
        std::vector<Question> questions;

        /// {"state": ..., "questions": {"<name>": {"type": ..., "instructions": ..., "criteria": ...}}}
        static Input from_json(const std::string & request);
    };
    struct Options {
        StopToken stop; ///< ends the run early (stop.h)
    };
    struct Answer {
        std::string         name;
        Type                type = Type::choice;
        size_t              choice     = 0; ///< the most probable option
        double              value      = 0; ///< of a score: the level; of noul: the probability of yes
        double              confidence = 0; ///< from 0 to 1
        std::vector<double> probabilities;  ///< of the options
    };
    struct Output {
        std::vector<Answer> answers;
        size_t              input_tokens = 0;

        std::string to_json(const Input & input) const; ///< {"answers": {"<name>": ...}, "usage": ...}
    };
};

class Speaker; // voices.h

/// Text to speech, or to music
struct TextToAudio {
    static constexpr const char * name = "text-to-audio";

    using Input = std::string;
    /// Those of GenerationOptions are for models that choose tokens; `seed` also for those that begin with noise.
    struct Options : GenerationOptions {
        /// The voice, in the way that the model wants it. Models with one voice, and those for music, need none.
        std::vector<float> speaker_embeddings; ///< numbers, which come with the model: files that end in .bin have them as float32

        std::optional<Audio> speaker_audio; ///< a few seconds of a recording

        /// The same, but prepared by Pipeline::create_speaker(), so that the model need not listen to the recording again. It comes
        /// before speaker_audio.
        std::shared_ptr<const Speaker> prepared_speaker;

        nlohmann::json       speaker;       ///< words and how they sound, for OuteTTS: the speaker files of its library

        /// The text as phonemes, for models that do not read letters. Without it, the input must be phonemes already.
        /// For Bert-VITS2 this gets the Chinese characters and returns the pinyin of each: "ni2 hao3" for "你好".
        /// It also gets each word of another script between them, and returns IPA: "hɛlˈoʊ" for "Hello".
        /// phonemizer.h has such functions.
        std::function<std::string(const std::string & text)> phonemize;

        double                exaggeration = 0.5;      ///< of the feelings in the voice, for Chatterbox
        std::optional<double> speed;                   ///< 1 for most models; those that cannot change it ignore it
        size_t                num_inference_steps = 5; ///< for models that take noise away step by step
        std::optional<double> guidance_scale;          ///< for music: how closely it follows the text; more than 1
    };
    using Output = Audio;
};

struct ImageClassification {
    static constexpr const char * name = "image-classification";

    using Input = Image;
    struct Options {
        size_t top_k = 5; ///< 0: all labels
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Label>; ///< best first
};

struct ZeroShotImageClassification {
    static constexpr const char * name = "zero-shot-image-classification";

    using Input = Image;
    struct Options {
        std::vector<std::string> labels;
        std::string              hypothesis_template = "This is a photo of {}.";
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Label>; ///< best first
};

struct ImageFeatureExtraction {
    static constexpr const char * name = "image-feature-extraction";

    using Input = Image;
    struct Options {
        bool pool = false; ///< one vector for the image, for models that make one
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = Tensor; ///< float32 [size] with pool, otherwise what the model makes, such as [patches, size]
};

/// In pixels of the image, from its top left
struct Box {
    float xmin = 0, ymin = 0, xmax = 0, ymax = 0;
};

struct Detection {
    std::string label;
    float       score = 0;
    Box         box;
};

struct ObjectDetection {
    static constexpr const char * name = "object-detection";

    using Input = Image;
    struct Options {
        float threshold = 0.5f; ///< of the scores
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Detection>; ///< best first
};

struct ZeroShotObjectDetection {
    static constexpr const char * name = "zero-shot-object-detection";

    using Input = Image;
    struct Options {
        std::vector<std::string> labels; ///< what to look for, such as "a red car"
        float                    threshold = 0.1f;
        size_t                   top_k     = 0; ///< 0: all
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Detection>; ///< best first
};

struct ImageSegmentation {
    static constexpr const char * name = "image-segmentation";

    enum class Subtask {
        automatic, ///< what the model is for
        semantic,  ///< one segment for each label
        panoptic,  ///< one for each object
    };
    struct Segment {
        std::string          label; ///< empty when the model only tells the foreground from the background
        std::optional<float> score; ///< of objects
        Image                mask;  ///< grey, of the size of the image: 255 where the segment is
    };

    using Input = Image;
    struct Options {
        Subtask subtask = Subtask::automatic;

        /// @name For objects
        /// @{
        float                    threshold      = 0.9f; ///< of the scores
        float                    mask_threshold = 0.5f; ///< of the probability that a pixel belongs to an object
        float                    overlap_mask_area_threshold = 0.5f; ///< how much of an object must be left where others cover it
        std::vector<std::string> labels_to_fuse;                     ///< that become one segment, such as "sky"
        /// @}
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = std::vector<Segment>;
};

struct BackgroundRemoval {
    static constexpr const char * name = "background-removal";

    using Input = Image;
    struct Options {
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = Image; ///< with an alpha channel, which is 0 where the background is
};

struct DepthEstimation {
    static constexpr const char * name = "depth-estimation";

    using Input = Image;
    struct Options {
        StopToken stop; ///< ends the run early (stop.h)
    };
    struct Output {
        Tensor depth; ///< float32 [height, width] of the image, in the unit of the model
        Image  image; ///< the same in grey: 0 for the lowest number and 255 for the highest one
    };
};

struct ImageToImage {
    static constexpr const char * name = "image-to-image";

    using Input = Image;
    struct Options {
        StopToken stop; ///< ends the run early (stop.h)
    };
    using Output = Image;
};

struct ImageToText {
    static constexpr const char * name = "image-to-text";

    using Input   = Image;
    using Options = Text2TextGeneration::Options;
    using Output  = Text2TextGeneration::Output;
};

struct DocumentQuestionAnswering {
    static constexpr const char * name = "document-question-answering";

    struct Input {
        Image       image;
        std::string question;
    };
    using Options = GenerationOptions; ///< at most 256 tokens when it has no limit
    struct Output {
        std::string  answer;
        FinishReason finish = FinishReason::stop;
    };
};

} // namespace transformers
