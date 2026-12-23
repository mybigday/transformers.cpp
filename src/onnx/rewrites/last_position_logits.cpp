#include "onnx/rewrites/last_position_logits.h"

#include "onnx/main_graph.h"

#include <functional>
#include <limits>
#include <map>
#include <set>
#include <vector>

namespace transformers::onnx {

std::optional<std::string> keep_last_position(const Blob & model, const std::string & output) {
    Reader          in(model);
    const MainGraph graph = read_main_graph(in);

    std::map<std::string, const Node *> makers;
    std::map<std::string, int>          uses;
    for (const auto & node : graph.nodes) {
        for (const auto & o : node.outputs) makers[o] = &node;
        for (const auto & i : node.inputs) ++uses[i];
    }
    // From the output back to the matrix multiplication, through operators that treat each position alone.
    const std::set<std::string> products{ "MatMul", "MatMulNBits", "MatMulInteger", "FusedMatMul" };
    const std::set<std::string> alone{ "Cast", "Identity", "Mul", "Div", "Add", "Tanh" };
    const std::function<std::vector<const Node *>(const std::string &, int)> find = [&](const std::string & name, int depth) -> std::vector<const Node *> {
        const auto maker = makers.find(name);
        if (maker == makers.end() || depth > 8) return {};
        const Node & node = *maker->second;
        // Others may need all positions of a value.
        const bool only_use = !graph.nested_uses.count(name) && (depth == 0 ? uses[name] == 0 : uses[name] == 1 && !graph.outputs.count(name));
        if (products.count(node.type)) return only_use ? std::vector<const Node *>{ &node } : std::vector<const Node *>{ nullptr };
        if (!alone.count(node.type)) return {};
        std::vector<const Node *> found;
        for (const auto & i : node.inputs) {
            for (const Node * n : find(i, depth + 1)) found.push_back(only_use ? n : nullptr);
        }
        return found;
    };
    const auto found = find(output, 0);
    if (found.size() != 1 || !found[0] || found[0]->inputs.empty() || !makers.count(found[0]->inputs[0])) return std::nullopt;
    const Node &      product = *found[0];
    const std::string prefix = "tfcpp/last/", hidden = prefix + "hidden";

    std::string edited;
    for (uint64_t pos = graph.body; pos < graph.end;) {
        const Field f = read_field(in, pos, graph.end);
        pos           = f.end;
        if (f.start != product.start) {
            in.append(f.start, f.end - f.start, edited);
            continue;
        }
        std::string slice;
        for (const std::string & name : { product.inputs[0], prefix + "start", prefix + "end", prefix + "axis" }) put_bytes(slice, 1, name);
        put_bytes(slice, 2, hidden);
        put_bytes(slice, 3, prefix + "slice");
        put_bytes(slice, 4, "Slice");
        put_bytes(edited, 1, slice);

        std::string node;
        bool        first = true;
        for (uint64_t p = f.body; p < f.end;) {
            const Field v = read_field(in, p, f.end);
            p             = v.end;
            if (v.number == 1 && first) {
                put_bytes(node, 1, hidden);
                first = false;
            } else {
                in.append(v.start, v.end - v.start, node);
            }
        }
        put_bytes(edited, 1, node);
    }
    put_bytes(edited, 5, int64_tensor(prefix + "start", { -1 }));
    put_bytes(edited, 5, int64_tensor(prefix + "end", { std::numeric_limits<int64_t>::max() }));
    put_bytes(edited, 5, int64_tensor(prefix + "axis", { 1 }));

    std::string out;
    for (uint64_t pos = 0; pos < in.size();) {
        const Field f = read_field(in, pos, in.size());
        pos           = f.end;
        if (f.number == 7 && f.wire == 2) {
            put_bytes(out, 7, edited);
        } else {
            in.append(f.start, f.end - f.start, out);
        }
    }
    return out;
}

} // namespace transformers::onnx
