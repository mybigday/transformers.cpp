#pragma once

#include "transformers/models.h"

#include <optional>
#include <string>
#include <vector>

// Text and times of speech recognition, for all models.
namespace transformers::speech {

using Task       = AutomaticSpeechRecognition;
using Chunk      = Task::Chunk;
using Timestamps = Task::Timestamps;

using TimedToken = AlignedSpeechModel::Token;

// The text of tokens, one after the other. Special tokens have none.
class Decoding {
public:
    // `space`: the token for a space, for vocabularies of characters such as those of wav2vec2, where the text of
    // a token does not depend on others.
    explicit Decoding(const Tokenizer & tokenizer, const std::optional<int64_t> & space = std::nullopt) : tokenizer_(&tokenizer), space_(space), stream_(tokenizer) {}

    std::string step(int64_t id); // empty when a character is not complete
    std::string finish() { return space_ ? std::string() : stream_.finish(); }

private:
    const Tokenizer *      tokenizer_;
    std::optional<int64_t> space_;
    DecodeStream           stream_;
};

// Puts the text of one output together, and tells the caller about it.
class Text {
public:
    Text(const Task::Options & options, size_t input) : options_(options), input_(input) {}

    bool        add(const std::string & text); // false when the caller wants no more
    bool        cancelled() const { return cancelled_; }
    std::string finish(); // without spaces around it

    const std::string & so_far() const { return text_; }

private:
    const Task::Options & options_;
    size_t                input_;
    std::string           text_;
    bool                  cancelled_ = false;
};

// Groups tokens into words, with punctuation. Each Chinese character is a word. Without `spaces`, for languages
// that do not have them, so is every character.
std::vector<Chunk> words_of(const std::vector<TimedToken> & tokens, Decoding decoding, bool spaces = true);

bool all_punctuation(const std::string & text); // false for an empty one

// Groups words into sentences, for models without segments of their own: these end at punctuation or a pause.
std::vector<Chunk> segments_of(const std::vector<Chunk> & words);

// Audio that is too long for a model at once
struct Window {
    size_t begin, end;           // in samples
    size_t keep_begin, keep_end; // the part of which the result is used; the rest is context
};

// All positions but the end are multiples of `unit`, the samples of one output of the model.
std::vector<Window> windows(size_t samples, size_t unit, int sampling_rate, const Task::Options & options, double length_s, double stride_s);

// Without overlap, each as long as possible and at most `length`, but split where it is quiet in the last `search` samples.
std::vector<Window> windows_between_words(const std::vector<float> & samples, size_t length, size_t search, int sampling_rate);

// How many samples there are for one output of an encoder; 0 when the configs do not say.
size_t samples_per_frame(const nlohmann::json & config, const FeatureExtractor & features);

} // namespace transformers::speech
