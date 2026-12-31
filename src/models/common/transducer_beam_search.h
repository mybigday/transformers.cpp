#pragma once

#include "models/common/hotwords.h"
#include "transformers/models.h"

#include <memory>
#include <vector>

namespace transformers {

// What the beam search needs from the graphs of a transducer.
class TransducerSteps {
public:
    struct Prediction { // what the decoder makes of a text
        std::vector<int64_t> before; // the tokens that it sees
        ValuePtr             hidden;
        std::vector<ValuePtr> state;
    };
    using PredictionPtr = std::shared_ptr<const Prediction>;

    struct Scores { // logits
        std::vector<float> tokens, durations; // no durations: each token takes one frame
    };

    virtual ~TransducerSteps() = default;
    virtual PredictionPtr after(const Prediction & text, int64_t token)       = 0;
    virtual void          score(size_t frame, const Prediction & text, Scores & out) = 0;
};

// Goes on with several texts at a time, for an audio of any length. Without durations it is the modified beam search of
// icefall, with one token in a frame at most. With them, texts wait at the frame that they have gone on to.
class TransducerBeamSearch {
public:
    using Token = AlignedSpeechModel::Token;

    struct Options {
        size_t              beams = 4;
        int64_t             blank = 0;
        std::vector<size_t> durations;    // in frames
        size_t              most     = 1; // tokens that take no frame, in a row
        Hotwords            hotwords;
    };

    TransducerBeamSearch(TransducerSteps & steps, Options options, TransducerSteps::PredictionPtr start);

    // Like AlignedSpeechModel::Stream. Tokens are added when all texts have them.
    void decode(size_t begin, size_t end, const AlignedSpeechModel::Clock & clock, std::vector<Token> & tokens);
    void finish(std::vector<Token> & tokens);

private:
    struct Text {
        TransducerSteps::PredictionPtr prediction;
        std::vector<Token>             tokens; // that were not given to the caller yet
        double                         score    = 0;
        Hotwords::State                hotwords = 0;
        bool                           behind   = false; // the decoder has not seen the last token
    };
    using Texts = std::vector<Text>;

    struct Next {
        double score;
        size_t text, token, duration;
    };

    static void add(Texts & to, Text text);
    Texts &     at(size_t frames);
    void        go_on(size_t frame, const AlignedSpeechModel::Clock & clock, Texts & texts);
    void        give(std::vector<Token> & tokens);

    TransducerSteps &       steps_;
    Options                 options_;
    std::vector<Texts>      waiting_; // by the frames until they go on
    TransducerSteps::Scores scores_;
    std::vector<double>     blocks_;
};

} // namespace transformers
