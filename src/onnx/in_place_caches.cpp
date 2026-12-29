#include "onnx/in_place_caches.h"

#include "onnx/main_graph.h"

#include <optional>

namespace transformers::onnx {

std::map<std::string, InPlace> in_place_caches(const Blob & model, bool multi_head) {
    Reader          in(model);
    const MainGraph graph = read_main_graph(in);

    // Which input and output of a node belong together. Attention has two pairs, for keys and values; it wants
    // the same length for both, so these are both in place or neither. In place, the output of attention is longer than what is in use,
    // so nothing else may read it: in Gemma 4 there are layers that use the cache of another one. After TensorScatter there is
    // always something that does, and it knows.
    struct Pairs {
        size_t input, output, count;
        bool   partial, readable;
    };
    const auto flag = [](const Node & node, const char * name, bool usual) {
        const Attribute * a = node.attribute(name);
        return a ? a->integer != 0 : usual;
    };
    const auto pairs_of = [&](const Node & node) -> std::optional<Pairs> {
        const auto has = [&](size_t inputs, size_t outputs) { return node.inputs.size() >= inputs && node.outputs.size() >= outputs; };
        if (node.type == "GroupQueryAttention" && !flag(node, "sliding_window_cache", false) && has(5, 3)) return Pairs{ 3, 1, 2, true, false };
        if (multi_head && node.type == "MultiHeadAttention" && has(9, 3) && !node.inputs[8].empty()) return Pairs{ 6, 1, 2, false, false };
        if (node.type == "TensorScatter" && has(2, 1)) return Pairs{ 0, 0, 1, false, true };
        return std::nullopt;
    };
    std::map<std::string, int> uses;
    for (const auto & node : graph.nodes) {
        for (const auto & i : node.inputs) ++uses[i];
    }
    std::map<std::string, InPlace> out;
    for (const auto & node : graph.nodes) {
        const auto pairs = pairs_of(node);
        if (!pairs) continue;
        // Whether the mask of the graph is all that there is. With `causal`, that is so when fuse_attention made the lengths, which cover all.
        const bool masked = node.inputs.size() > 10 && !node.inputs[10].empty() && (!flag(node, "causal", true) || node.inputs[5].rfind("tfcpp/attention/lengths", 0) == 0);
        bool       usable = true;
        for (size_t i = 0; i < pairs->count; ++i) {
            const std::string & past = node.inputs[pairs->input + i], & present = node.outputs[pairs->output + i];
            usable = usable && graph.inputs.count(past) && graph.outputs.count(present) && uses[past] == 1 && !graph.nested_uses.count(past);
            usable = usable && (pairs->readable || (!uses.count(present) && !graph.nested_uses.count(present)));
        }
        for (size_t i = 0; usable && i < pairs->count; ++i) out[node.outputs[pairs->output + i]] = { node.inputs[pairs->input + i], pairs->partial, masked };
    }
    return out;
}

} // namespace transformers::onnx
