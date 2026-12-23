#pragma once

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

} // namespace transformers
