#pragma once

#include "transformers/decoder.h"
#include "transformers/error.h"
#include "transformers/model.h"
#include "transformers/processor.h"
#include "transformers/tasks.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/// @file
/// What a pipeline needs of a model, for each kind of model. An implementation knows the graphs, and works on tensors
/// and token ids; the pipeline of a task prepares the inputs with the processor or the tokenizer, and makes text of the
/// tokens. These are for the registry what the AutoModelFor... classes are for transformers:
///
/// ```cpp
/// registry.add<CausalLanguageModel>({ "mine", matches, create });
/// ```
namespace transformers {

class TextModel {
public:
    static constexpr const char * name = "text model";
    virtual ~TextModel()               = default;

    virtual Tensor hidden_states(const ValueMap & tokens) = 0; ///< [texts, tokens, size], or [texts, size] from a graph that does the pooling itself
};

class SequenceClassificationModel {
public:
    static constexpr const char * name     = "sequence classification model";
    virtual ~SequenceClassificationModel() = default;

    virtual Tensor logits(const ValueMap & tokens) = 0; ///< [texts, labels]
};

class TokenClassificationModel {
public:
    static constexpr const char * name  = "token classification model";
    virtual ~TokenClassificationModel() = default;

    virtual Tensor logits(const ValueMap & tokens) = 0; ///< [texts, tokens, labels]
};

class QuestionAnsweringModel {
public:
    static constexpr const char * name = "question answering model";
    virtual ~QuestionAnsweringModel()  = default;

    struct Logits {
        Tensor start, end; ///< [texts, tokens]: whether an answer begins or ends with the token
    };
    virtual Logits logits(const ValueMap & tokens) = 0;
};

class MaskedLanguageModel {
public:
    static constexpr const char * name = "masked language model";
    virtual ~MaskedLanguageModel()     = default;

    virtual Tensor logits(const ValueMap & tokens) = 0; ///< [texts, tokens, vocabulary]
};

class CausalLanguageModel {
public:
    static constexpr const char * name = "causal language model";
    virtual ~CausalLanguageModel()     = default;

    virtual const Decoder &           decoder() const  = 0; ///< for generate()
    virtual const GenerationOptions & defaults() const = 0;
};

/// Language models whose prompt can have images and audio. Some can also answer with them.
class MultimodalLanguageModel {
public:
    static constexpr const char * name = "multimodal language model";
    virtual ~MultimodalLanguageModel() = default;

    struct Prompt {
        std::vector<int64_t> ids;     ///< for generate()
        ValueMap             context;
    };
    virtual Prompt                    encode(const ValueMap & inputs, DecoderCache * cache = nullptr) const = 0; ///< of one text, from the processor
    virtual const Decoder &           decoder() const                       = 0;
    virtual const GenerationOptions & defaults() const                      = 0;

    /// For models that make more than text: what they can make, and an answer in the form of `options.output`, which is one of
    /// these and not text. The options are as the caller gave them, without the defaults.
    struct Media {
        std::vector<int64_t> ids; ///< of the text that comes with it, if any
        FinishReason         finish = FinishReason::stop;
        std::vector<Image>   images;
        std::optional<Audio> audio;
    };
    virtual std::vector<Modality> output_modalities() const { return { Modality::text }; }
    virtual Media                 generate(const Prompt & /*prompt*/, const AnyToAny::Options & /*options*/) const { throw Error("the model only makes text"); }
};

/// Models with an encoder that reads the input once, and a decoder that looks at what it made of it.
class ConditionalGenerationModel {
public:
    virtual ~ConditionalGenerationModel() = default;

    virtual ValueMap                  encode(const ValueMap & inputs) const = 0; ///< the context for generate()
    virtual const Decoder &           decoder() const                       = 0;
    virtual const GenerationOptions & defaults() const                      = 0;
    virtual int64_t                   start() const                         = 0; ///< the token that the output begins with
};

/// For text
class Seq2SeqLanguageModel : public ConditionalGenerationModel {
public:
    static constexpr const char * name = "sequence-to-sequence language model";
};

/// For images
class VisionSeq2SeqModel : public ConditionalGenerationModel {
public:
    static constexpr const char * name = "vision sequence-to-sequence model";

    /// What the output begins with when there is a prompt: the prompt alone, or the start token too.
    virtual bool prompt_replaces_start() const = 0;
};

class ImageModel {
public:
    static constexpr const char * name = "image model";
    virtual ~ImageModel()              = default;

    struct Features {
        Tensor hidden_states; ///< [images, patches, size], or what the model has; empty when it only makes the other one
        Tensor pooled;        ///< [images, size]; empty when the model does not make it
    };
    virtual Features features(const ValueMap & images) = 0;
};

class ImageClassificationModel {
public:
    static constexpr const char * name  = "image classification model";
    virtual ~ImageClassificationModel() = default;

    virtual Tensor logits(const ValueMap & images) = 0; ///< [images, labels]
};

class ZeroShotImageClassificationModel {
public:
    static constexpr const char * name          = "zero-shot image classification model";
    virtual ~ZeroShotImageClassificationModel() = default;

    virtual Tensor logits(const ValueMap & images, const ValueMap & tokens) = 0; ///< [images, texts]

    /// Whether each logit is a probability of its own, so that all texts can be wrong.
    virtual bool independent() const = 0;

    /// The number of tokens that all texts must have; 0: any
    virtual size_t text_length() const = 0;
};

/// What a detection model finds in one image. The coordinates are relative to the image that the processor made, from 0
/// to 1.
struct FoundObject {
    size_t label = 0;
    float  score = 0;
    Box    box;
};

class ObjectDetectionModel {
public:
    static constexpr const char * name = "object detection model";
    virtual ~ObjectDetectionModel()    = default;

    virtual std::vector<FoundObject> detect(const ValueMap & image, float threshold) = 0; ///< in any order
};

class ZeroShotObjectDetectionModel {
public:
    static constexpr const char * name      = "zero-shot object detection model";
    virtual ~ZeroShotObjectDetectionModel() = default;

    /// The label of what it finds is an index of `labels`.
    virtual std::vector<FoundObject> detect(const ValueMap & image, const std::vector<std::string> & labels, const Tokenizer & tokenizer, float threshold) = 0;
};

class ImageSegmentationModel {
public:
    static constexpr const char * name = "image segmentation model";
    virtual ~ImageSegmentationModel()  = default;

    struct Logits {
        Tensor classes; ///< [images, objects, labels + 1], the last of which is for no object; empty for semantic segmentation
        Tensor masks;   ///< [images, objects or labels, height, width]
    };
    virtual Logits logits(const ValueMap & images) = 0;
};

class BackgroundRemovalModel {
public:
    static constexpr const char * name = "background removal model";
    virtual ~BackgroundRemovalModel()  = default;

    virtual Tensor foreground(const ValueMap & images) = 0; ///< probabilities [images, height, width]
};

class DepthEstimationModel {
public:
    static constexpr const char * name = "depth estimation model";
    virtual ~DepthEstimationModel()    = default;

    virtual Tensor depth(const ValueMap & images) = 0; ///< [images, height, width]
};

class ImageToImageModel {
public:
    static constexpr const char * name = "image-to-image model";
    virtual ~ImageToImageModel()       = default;

    virtual Tensor reconstruct(const ValueMap & images) = 0; ///< [images, channels, height, width], from 0 to 1
};

class VoiceActivityModel {
public:
    static constexpr const char * name = "voice activity model";
    virtual ~VoiceActivityModel()      = default;

    /// One audio, which is given in parts of any length. It must not outlive the model. Streams of one model can be used by
    /// different threads at the same time.
    class Stream {
    public:
        virtual ~Stream() = default;

        /// The probability of speech for each frame that is complete now
        virtual std::vector<float> push(const float * samples, size_t count) = 0;
    };
    virtual std::unique_ptr<Stream> stream(int sampling_rate) const = 0; ///< throws when the model does not know the rate
    virtual size_t                  frame_length(int sampling_rate) const = 0; ///< in samples
};

class AudioClassificationModel {
public:
    static constexpr const char * name  = "audio classification model";
    virtual ~AudioClassificationModel() = default;

    virtual Tensor logits(const ValueMap & features) = 0; ///< [audios, labels]
};

class ZeroShotAudioClassificationModel {
public:
    static constexpr const char * name          = "zero-shot audio classification model";
    virtual ~ZeroShotAudioClassificationModel() = default;

    virtual Tensor logits(const ValueMap & features, const ValueMap & tokens) = 0; ///< [audios, texts]
};

class DecisionModel {
public:
    static constexpr const char * name = "decision model";
    virtual ~DecisionModel()           = default;

    struct Scores {
        std::vector<std::vector<double>> options; ///< for each question
        bool                             probabilities = false; ///< else logits
        size_t                           input_tokens  = 0;
    };
    virtual Scores score(const Decision::Input & input) = 0;

    /// How many options a question can have, and how the answer is read
    struct Traits {
        size_t min_options = 2, max_options = 255;
        enum class Confidence { distance, entropy, probability } confidence = Confidence::distance;
        bool median = false; ///< the level of a score is the median, else the mean
    };
    virtual Traits traits() const { return {}; }
};

class TextToAudioModel {
public:
    static constexpr const char * name = "text-to-audio model";
    virtual ~TextToAudioModel()        = default;

    /// What the tokenizer gets for a text
    struct Prompt {
        std::string text;
        bool        special_tokens = true;
    };
    virtual Prompt prompt(const std::string & text, const TextToAudio::Options & options) const {
        return { options.phonemize ? options.phonemize(text) : text };
    }

    /// What generate() gets: the tokens of the prompt, unless the model reads something else.
    virtual ValueMap encode(const Tokenizer & tokenizer, const std::string & text, const TextToAudio::Options & options) const;

    virtual Audio generate(const ValueMap & inputs, const TextToAudio::Options & options) = 0; ///< for one text

    /// For models that speak like a recording: the rate that it must have, and what they make of it. generate() gets that back as the
    /// values of Options::prepared_speaker, which are of this model.
    virtual int      speaker_sampling_rate() const { return 0; }
    virtual ValueMap encode_speaker(const Audio & recording);
};

/// Speech models that say what they hear at each moment: CTC and transducers.
class AlignedSpeechModel {
public:
    static constexpr const char * name = "CTC or transducer model";
    virtual ~AlignedSpeechModel()      = default;

    struct Token {
        int64_t id;
        double  start = 0, end = 0; ///< in seconds
    };

    /// When the frames of a window are
    struct Clock {
        double start = 0, step = 0; ///< in seconds
        double limit = 0;           ///< the end of the audio

        double at(size_t frame) const { return std::min(limit, start + static_cast<double>(frame) * step); }
    };

    /// One audio, from the beginning to the end.
    class Stream {
    public:
        virtual ~Stream() = default;

        /// Takes the next window, and returns how many frames it has.
        virtual size_t encode(const ValueMap & features) = 0;

        /// Adds the tokens of some frames, which follow those of the last call; the window that they are in can be
        /// another one. The last token can become longer.
        virtual void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) = 0;

        /// Adds the tokens that were not certain before the end of the audio, for models that search for the best text.
        virtual void finish(std::vector<Token> & /*tokens*/) {}

        virtual std::string language() const { return {}; } ///< a code, for models that know it
    };

    /// Throws for an option that the model does not have.
    virtual std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) = 0;

    /// Whether the model remembers what it has heard. It gets the whole audio as one window then.
    virtual bool remembers() const { return false; }

    /// How many seconds of silence have to follow the audio for the model to say the last words.
    virtual double silence() const { return 0; }
};

/// Speech models that generate text.
class SpeechSeq2SeqModel {
public:
    static constexpr const char * name = "speech sequence-to-sequence model";
    virtual ~SpeechSeq2SeqModel()      = default;

    struct Token {
        int64_t               id = 0;
        std::optional<double> time;               ///< of a timestamp, in seconds from the beginning of the part
        double                start = 0, end = 0; ///< of text, when timestamps of words are wanted
    };

    /// Called with tokens that nothing will change any more; false ends the output.
    using OnTokens = std::function<bool(const std::vector<int64_t> & ids)>;

    /// One audio, in one or more parts.
    class Stream {
    public:
        virtual ~Stream() = default;

        /// The text of the next part, which has so many samples.
        virtual std::vector<Token> generate(const ValueMap & features, size_t samples, const OnTokens & on_tokens) = 0;

        virtual std::string  language() const { return {}; }
        virtual FinishReason finish() const = 0;
    };

    /// Throws for an option that the model does not have.
    virtual std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) = 0;

    virtual size_t window() const = 0; ///< the samples that it can hear at once

    /// Such a model finds its way through longer audio itself, and overlapping parts can be joined.
    virtual bool has_timestamps() const { return false; }

    /// The tokens can have the times of their words, but the model does not write timestamps itself.
    virtual bool has_word_times() const { return false; }

    /// Audio longer than the window is best split where it is quiet, in so many samples at the end of a window. 0: anywhere.
    virtual size_t quiet_search() const { return 0; }
};

} // namespace transformers
