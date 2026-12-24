#pragma once

#include "transformers/source.h"

#include <optional>
#include <string>

namespace transformers::onnx {

// Moves nodes that transpose weights of the main graph out of its subgraphs, so that there is one for all of them. Decoders with a
// branch for the first step and one for the others have such nodes, for logits from the token embeddings. ONNX Runtime computes them
// as it loads the model, and frees the result after it has packed it for the products, but only in the main graph: each subgraph keeps
// a copy. The results are the same. Nothing when there is no such node for a large matrix. The result is a copy, so the weights should
// be external.
std::optional<std::string> share_transposed_weights(const Blob & model);

} // namespace transformers::onnx
