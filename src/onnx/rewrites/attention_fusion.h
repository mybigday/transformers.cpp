#pragma once

#include "onnx/rewrites/rotary_embedding.h"
#include "transformers/source.h"

#include <optional>
#include <string>

namespace transformers::onnx {

// Puts the attention operators of ONNX Runtime where the graph computes attention step by step, as many exports do, also in the
// graphs inside of If, and RotaryEmbedding for what turns their queries and keys. With them, caches can be in place. Nothing when there is none that it knows. The result is a copy, so the
// weights should be external. `read` is for tables of cosines that are external: without it, those rotations stay as they are.
// `only_causal` is for providers whose GroupQueryAttention always hides later tokens: the caches stay as they are unless the masks of all do so too.
std::optional<std::string> fuse_attention(const Blob & model, const ReadData & read = nullptr, bool only_causal = false);

} // namespace transformers::onnx
