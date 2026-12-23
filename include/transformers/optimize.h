#pragma once

/// @file
/// Changes the graphs of a model repo to run faster, once and ahead of time. The library itself never changes weights as it
/// loads a model; this does.

#include "transformers/source.h"

#include <functional>
#include <string>
#include <vector>

namespace transformers {

struct OptimizeOptions {
    /// Keep only these transformers.js dtypes, as gtuf::PackOptions::dtypes; empty keeps all.
    std::vector<std::string> dtypes;

    /// In graphs with weights of 4 or 8 bits (MatMulNBits) whose last product, which makes the logits, still has float weights:
    /// round those to 8 bits. When the token embeddings are the same weights, both then share the rounded ones.
    bool quantize_head = true;

    /// Join attention that is written out as many nodes, as SessionOptions::fuse_operators does at each load. The graphs then
    /// run only where ONNX Runtime has these operators in this form: on the CPU, but not with WebGPU, for example.
    bool fuse_operators = false;

    std::function<void(const std::string &)> log, warn;
};

/// The same repo with the changed graphs in place of the original ones. It reads from `source` when it is read itself: write it
/// with gtuf::pack() or gtuf::unpack().
ModelSourcePtr optimize(const ModelSourcePtr & source, const OptimizeOptions & options = {});

} // namespace transformers
