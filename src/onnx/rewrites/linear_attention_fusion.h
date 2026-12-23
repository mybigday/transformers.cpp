#pragma once

#include "transformers/source.h"

#include <optional>
#include <string>

namespace transformers::onnx {

// Puts LinearAttention where a gated delta network, as in Qwen3.5, is a Scan over the tokens. ONNX Runtime has the operator since
// 1.30, but few models use it. Nothing when there is no such Scan. The result is a copy, so the weights should be external.
std::optional<std::string> fuse_linear_attention(const Blob & model);

} // namespace transformers::onnx
