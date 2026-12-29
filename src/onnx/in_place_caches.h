#pragma once

#include "transformers/source.h"

#include <map>
#include <string>

namespace transformers::onnx {

struct InPlace {
    std::string input;
    bool        partial; // ValueInfo::in_place_partial
    bool        masked = false; // ValueInfo::in_place_masked
};

// The outputs of the graph that can be in the memory of an input which they continue, as key/value caches do:
// one operator reads the input and writes the output, and it can add to it in place. These are
// GroupQueryAttention, TensorScatter, and MultiHeadAttention when it is told the length in use.
std::map<std::string, InPlace> in_place_caches(const Blob & model, bool multi_head = true);

} // namespace transformers::onnx
