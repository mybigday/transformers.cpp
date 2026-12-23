#pragma once

#include "saved_chats.h"
#include "transformers/pipeline.h"
#include "transformers/stop.h"
#include "voices.h"

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace transformers::serve {

using IsCancelled = std::function<bool()>; // can be asked from any thread

// Stops a run when the client is gone, or the server ends.
class StopWhen {
public:
    explicit StopWhen(IsCancelled cancelled);
    ~StopWhen();
    StopToken token() const { return stop_.token(); }

private:
    StopSource              stop_;
    std::mutex              mutex_;
    std::condition_variable changed_;
    bool                    done_ = false;
    std::thread             thread_; // last: it uses the others
};

// Lets one request in at a time, in the order in which they came.
class Queue {
public:
    class Turn {
    public:
        Turn(Queue & queue, const IsCancelled & cancelled); // waits; throws Cancelled
        ~Turn();
        Turn(const Turn &)             = delete;
        Turn & operator=(const Turn &) = delete;

    private:
        Queue & queue_;
    };

private:
    std::mutex              mutex_;
    std::condition_variable changed_;
    std::deque<const Turn *> waiting_; // the first one has its turn
};

struct ModelSettings {
    LoadOptions                               load;
    size_t                                    cached_chats = 2; // how many chats go on without reading them again
    std::filesystem::path                     cache_dir;        // where they are kept when the server ends; empty: nowhere
    std::optional<FeatureExtraction::Pooling> pooling;          // of embeddings; not set: as the model says, or else mean
    ModelSourcePtr                            voices;           // more of them, or null

    // By language, such as "en-us", for speech models that do not read letters
    std::vector<std::pair<std::string, Phonemizer>> phonemizers;
};

// A model and the pipelines that requests need of it, which are made when they are used first. Can be used by many threads.
class ServedModel {
public:
    ServedModel(std::string name, ModelSourcePtr source, std::shared_ptr<Backend> backend, ModelSettings settings, std::shared_ptr<const Registry> registry);
    ~ServedModel();

    const std::string & name() const { return name_; }

    // Makes the pipeline that most requests will need. Returns the name of its task.
    std::string load();

    struct Generated {
        TextGeneration::Output output;
        size_t                 cached_tokens = 0; // of the prompt
    };
    Generated generate(const ImageTextToText::Input & input, TextGeneration::Options options, const IsCancelled & cancelled);

    void save_chats(); // when there is a directory for them; says what goes wrong

    int sampling_rate(); // of the audio that the model takes

    Decision::Output decide(const Decision::Input & input, const IsCancelled & cancelled);

    struct Embeddings {
        std::vector<Tensor> vectors;
        size_t              tokens = 0;
    };
    Embeddings embed(const std::vector<std::string> & texts, const IsCancelled & cancelled);

    struct Transcribed {
        AutomaticSpeechRecognition::Output output;
        double                             seconds = 0; // of the audio
    };
    Transcribed transcribe(const std::string & file, AutomaticSpeechRecognition::Options options, const IsCancelled & cancelled);

    // Says a text in parts, and calls `part` with each.
    void speak(const std::string & text, const std::string & voice, const std::string & language, TextToAudio::Options options, const std::function<void(Audio)> & part,
               const IsCancelled & cancelled);

private:
    CachedChat &           chat_for(const std::string & prompt);
    TextGeneration::Output run(CachedChat & chat, const ImageTextToText::Input & input, const TextGeneration::Options & options);

    template <class Task> bool        supports() const;
    template <class Task> std::unique_ptr<Pipeline<Task>> make() const;
    void                              make_generator();
    FeatureExtraction::Pooling        pooling() const;

    std::string                     name_;
    ModelSourcePtr                  source_;
    std::shared_ptr<Backend>        backend_;
    ModelSettings                   settings_;
    std::shared_ptr<const Registry> registry_;

    std::once_flag rate_read_;
    int            rate_ = 0;

    Queue                                                 queue_; // for all below
    std::unique_ptr<Pipeline<TextGeneration>>             text_;
    std::unique_ptr<Pipeline<ImageTextToText>>            multimodal_; // instead of the other, when the model has it
    std::string                                           no_media_;   // why it has not
    std::unique_ptr<Pipeline<Decision>>                   decision_;
    std::unique_ptr<Pipeline<FeatureExtraction>>          features_;
    std::unique_ptr<Pipeline<AutomaticSpeechRecognition>> recognizer_;
    std::unique_ptr<Pipeline<TextToAudio>>                speaker_;
    std::optional<Voices>                                 voices_;    // of speaker_
    std::shared_ptr<const Tokenizer>                      tokenizer_; // of features_, to count
    std::vector<CachedChat>                               chats_;
    uint64_t                                              uses_ = 0;
};

} // namespace transformers::serve
