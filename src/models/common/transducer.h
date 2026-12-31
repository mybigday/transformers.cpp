#pragma once

#include "models/common/transducer_beam_search.h"
#include "transformers/models.h"

#include <memory>

// What transducers share: an encoder of the audio, a decoder of the tokens so far, and a joint graph that says from both
// what comes next.
namespace transformers {

struct Transducer {
    std::shared_ptr<Model> encoder; // "encoder"
    std::shared_ptr<Model> search;  // "decoder" and "joint"
};

// `encoder_threads` is for when the user does not say how many; 0 leaves it to the runtime.
Transducer load_transducer(ModelContext & context, int encoder_threads = 0);

inline bool has_transducer(const ModelContext & context) { return context.has_graph("encoder_model") && context.has_graph("decoder_model") && context.has_graph("joint_model"); }

// Row `row` of [1, rows, size] in the shape that a graph wants, with ones before the size. Shares the memory.
ValuePtr row_of(const Tensor & from, size_t row, size_t rank);

// The decoder and the joint graph of one search.
class TransducerSearch final : public TransducerSteps {
public:
    struct Names {
        const char * ids       = "input_ids";
        const char * predicted = "decoder_hidden_states"; // by the decoder
        const char * heard     = "encoder_hidden_states"; // for the joint graph, as the next one
        const char * text      = "decoder_hidden_states";
        const char * tokens    = "token_logits";
        const char * durations = "duration_logits"; // when the graph has it
    };

    // `language` is for graphs with such an input. `state` is the shape of that of the decoder, if it has one; empty: as the
    // graph says.
    explicit TransducerSearch(const Model & graphs, const Names & names, int64_t language = 0, Shape state = {});

    PredictionPtr begin(size_t context, int64_t blank); // the decoder sees `context` tokens, all blank before the text
    void          hear(Tensor hidden) { hidden_ = std::move(hidden); } // [1, frames, size]

    PredictionPtr after(const Prediction & text, int64_t token) override;
    void          score(size_t frame, const Prediction & text, Scores & out) override;

    // Which tokens the model can say at all: the graph gives others a score that no token has otherwise.
    std::vector<bool> allowed(const Prediction & text);

private:
    PredictionPtr predict(std::vector<int64_t> before, const std::vector<ValuePtr> & state);

    Names                    names_;
    std::unique_ptr<Binding> decoder_, joint_;
    DType                    ids_;
    Shape                    heard_; // of one frame
    std::vector<ValuePtr>    zeros_; // the state of a new text
    bool                     has_durations_;
    Tensor                   hidden_;
};

// Nothing when the options do not ask for one.
std::unique_ptr<TransducerBeamSearch> make_beam_search(const AutomaticSpeechRecognition::Options & options, TransducerSteps & steps, TransducerSteps::PredictionPtr start, TransducerBeamSearch::Options search);

} // namespace transformers
