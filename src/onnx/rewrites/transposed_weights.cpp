#include "onnx/rewrites/transposed_weights.h"

#include "onnx/proto.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

namespace transformers::onnx {

namespace {

constexpr int64_t kLeast = 16384; // numbers in the weights

class Mover {
public:
    explicit Mover(Reader & in) : in_(in) {}

    // The main graph; empty when nothing changes.
    std::string run(const Field & message) {
        std::set<std::string> weights;
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number == 5 && f.wire == 2) weight(f, weights);
        });
        const std::string rest = graph(message, weights, 0);
        std::string       out;
        for (const auto & name : moved_) {
            std::string node;
            put_bytes(node, 1, name);
            put_bytes(node, 2, turned(name));
            put_bytes(node, 3, turned(name));
            put_bytes(node, 4, "Transpose");
            put_integers(node, "perm", { 1, 0 });
            put_bytes(out, 1, node);
        }
        return moved_.empty() ? out : out + rest;
    }

private:
    static std::string turned(const std::string & weight) { return "tfcpp/turned/" + weight; }

    // Adds the name of a large matrix.
    void weight(const Field & tensor, std::set<std::string> & weights) {
        std::vector<int64_t> dims;
        std::string          name;
        each(in_, tensor.body, tensor.end, [&](const Field & f) {
            if (f.number == 1) read_integers(in_, f, dims);
            if (f.number == 8 && f.wire == 2) name = text_of(in_, f);
        });
        if (dims.size() == 2 && dims[0] > 0 && dims[1] > 0 && dims[0] > (kLeast - 1) / dims[1]) weights.insert(name);
    }

    std::string graph(const Field & message, const std::set<std::string> & weights, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        std::vector<Operator> nodes;
        std::set<std::string> elsewhere; // values that are returned, or read by graphs inside of this one
        std::set<std::string> own;       // names that hide those of the main graph
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.wire != 2) return;
            if (f.number == 1) nodes.push_back(read_operator(in_, f));
            if (f.number == 5) {
                each(in_, f.body, f.end, [&](const Field & v) {
                    if (v.number == 8 && v.wire == 2) own.insert(text_of(in_, v));
                });
            }
            if (f.number == 11) own.insert(read_info(in_, f).name);
            if (f.number == 12) elsewhere.insert(read_info(in_, f).name);
        });
        for (const auto & n : nodes) {
            own.insert(n.outputs.begin(), n.outputs.end());
            for (const auto & a : n.attributes) {
                if (a.graph) graph_reads(in_, *a.graph, elsewhere, depth + 1);
            }
        }
        std::set<std::string> outside = weights;
        if (depth > 0) {
            for (const auto & name : own) outside.erase(name);
        }

        std::map<std::string, std::string> names; // of the transposed weights: here, and in the main graph
        for (const auto & n : nodes) {
            const Attribute * perm = n.attribute("perm");
            if (depth == 0 || n.type != "Transpose" || n.inputs.size() != 1 || n.outputs.size() != 1 || !outside.count(n.inputs[0])) continue;
            if ((perm && perm->integers != std::vector<int64_t>{ 1, 0 }) || elsewhere.count(n.outputs[0])) continue;
            names[n.outputs[0]] = turned(n.inputs[0]);
            moved_.insert(n.inputs[0]);
        }

        std::string out;
        size_t      next = 0;
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number != 1 || f.wire != 2) return in_.append(f.start, f.end - f.start, out);
            const Operator & n = nodes[next++];
            if (n.outputs.size() == 1 && names.count(n.outputs[0])) return;
            const bool renamed = std::any_of(n.inputs.begin(), n.inputs.end(), [&](const std::string & i) { return names.count(i) > 0; });
            const bool nested  = std::any_of(n.attributes.begin(), n.attributes.end(), [](const Attribute & a) { return a.graph.has_value(); });
            if (!renamed && !nested) return in_.append(f.start, f.end - f.start, out);
            put_bytes(out, 1, node(f, names, outside, depth));
        });
        return out;
    }

    // Copies a node with the new names of its inputs, and with changed graphs inside.
    std::string node(const Field & message, const std::map<std::string, std::string> & names, const std::set<std::string> & weights, int depth) {
        std::string out;
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number == 1 && f.wire == 2) {
                if (const auto it = names.find(text_of(in_, f)); it != names.end()) return put_bytes(out, 1, it->second);
            }
            if (f.number != 5 || f.wire != 2) return in_.append(f.start, f.end - f.start, out);
            std::string attribute;
            each(in_, f.body, f.end, [&](const Field & v) {
                if (v.number == 6 && v.wire == 2) put_bytes(attribute, 6, graph(v, weights, depth + 1));
                else in_.append(v.start, v.end - v.start, attribute);
            });
            put_bytes(out, 5, attribute);
        });
        return out;
    }

    Reader &              in_;
    std::set<std::string> moved_; // the weights
};

} // namespace

std::optional<std::string> share_transposed_weights(const Blob & model) {
    Reader      in(model);
    std::string out;
    bool        changed = false;
    each(in, 0, in.size(), [&](const Field & f) {
        if (f.number == 7 && f.wire == 2) {
            const std::string graph = Mover(in).run(f);
            if (!graph.empty()) {
                changed = true;
                return put_bytes(out, 7, graph);
            }
        }
        in.append(f.start, f.end - f.start, out);
    });
    if (!changed) return std::nullopt;
    return out;
}

} // namespace transformers::onnx
