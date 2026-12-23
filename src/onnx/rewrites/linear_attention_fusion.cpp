#include "onnx/rewrites/linear_attention_fusion.h"

#include "onnx/proto.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>

namespace transformers::onnx {

namespace {

// The name of a tensor, and its numbers when it is a list of one int64
std::pair<std::string, std::optional<int64_t>> read_axis(Reader & in, const Field & tensor) {
    std::string            name;
    std::vector<int64_t>   dims, values;
    std::optional<int64_t> raw;
    int64_t                type = 0;
    each(in, tensor.body, tensor.end, [&](const Field & f) {
        if (f.number == 1) read_integers(in, f, dims);
        if (f.number == 2 && f.wire == 0) type = static_cast<int64_t>(f.value);
        if (f.number == 7) read_integers(in, f, values);
        if (f.number == 8 && f.wire == 2) name = text_of(in, f);
        if (f.number == 9 && f.wire == 2 && f.end - f.body == 8) {
            uint64_t bits = 0;
            for (uint64_t i = f.end; i-- > f.body;) bits = bits << 8 | in.byte(i);
            raw = static_cast<int64_t>(bits);
        }
    });
    if (type != 7 || dims.size() > 1) return { name, std::nullopt };
    return { name, values.size() == 1 ? values[0] : raw };
}

// What the body of a Scan computes, as a formula of its inputs #0, #1, ... Sums and products have their parts in alphabetical
// order, and axes are numbers.
std::vector<std::string> formulas(Reader & in, const Field & body) {
    std::map<std::string, std::string> known;
    std::vector<std::string>           outputs;
    size_t                             inputs = 0;
    each(in, body.body, body.end, [&](const Field & f) {
        if (f.wire != 2) return;
        if (f.number == 5) {
            const auto [name, axis] = read_axis(in, f);
            known[name]             = axis ? std::to_string(*axis) : "?";
        }
        if (f.number != 11 && f.number != 12) return;
        std::string name;
        each(in, f.body, f.end, [&](const Field & v) {
            if (v.number == 1 && v.wire == 2) name = text_of(in, v);
        });
        if (f.number == 12) outputs.push_back(name);
        else known[name] = "#" + std::to_string(inputs++);
    });
    each(in, body.body, body.end, [&](const Field & f) { // the nodes are in the order in which they run
        if (f.number != 1 || f.wire != 2) return;
        const Operator           node = read_operator(in, f);
        std::vector<std::string> parts;
        for (const auto & i : node.inputs) {
            const auto it = known.find(i);
            parts.push_back(it == known.end() ? "?" : it->second);
        }
        if (node.type == "Add" || node.type == "Mul") std::sort(parts.begin(), parts.end());
        std::string text = node.type;
        if (const Attribute * keep = node.attribute("keepdims"); node.type == "ReduceSum" && !(keep && keep->integer == 0)) text += "Keep";
        text += "(";
        for (const auto & p : parts) text += (&p == &parts[0] ? "" : ",") + p;
        text += ")";
        // Long only for something else, and then it could grow without end.
        if (text.size() > 4096) text = "?";
        if (node.type == "Identity" && parts.size() == 1) text = parts[0];
        for (const auto & o : node.outputs) known[o] = text;
    });
    for (auto & o : outputs) o = known.count(o) ? known.at(o) : "?";
    return outputs;
}

// S = exp(g) S, then S += k (beta (v - S^T k))^T, and y = S^T q; the inputs are S, q, k, v, beta, g.
bool is_gated_delta(const std::vector<std::string> & found) {
    const auto pair = [](const char * op, std::string a, std::string b) {
        if (b < a) std::swap(a, b);
        return op + ("(" + a + "," + b + ")");
    };
    const auto wide = [](const std::string & x, const char * axis) { return "Unsqueeze(" + x + "," + axis + ")"; };
    const auto sum  = [](const std::string & x) { return "ReduceSum(" + x + ",-2)"; };

    const std::string key = wide("#2", "-1"), faded = pair("Mul", "#0", wide(wide("Exp(#5)", "-1"), "-1"));
    const std::string change = pair("Mul", "Sub(#3," + sum(pair("Mul", faded, key)) + ")", wide("#4", "-1"));
    const std::string state  = pair("Add", faded, pair("Mul", key, wide(change, "-2")));
    return found == std::vector<std::string>{ state, sum(pair("Mul", state, wide("#1", "-1"))) };
}

class Rewriter {
public:
    explicit Rewriter(Reader & in) : in_(in) {}

    std::string graph(const Field & message, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        std::string out;
        if (depth == 0) {
            each(in_, message.body, message.end, [&](const Field & f) {
                if (f.number != 11 || f.wire != 2) return;
                Info info          = read_info(in_, f);
                shapes_[info.name] = std::move(info.shape);
            });
        }
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number == 1 && f.wire == 2) node(f, depth, out);
            else in_.append(f.start, f.end - f.start, out);
        });
        if (depth == 0 && layers_) {
            put_bytes(out, 5, int64_tensor("tfcpp/gdn/joined", { 0, 0, -1 }));
            for (const auto heads : heads_) put_bytes(out, 5, int64_tensor("tfcpp/gdn/heads" + std::to_string(heads), { 0, 0, heads, -1 }));
        }
        return out;
    }

    bool has_layers() const { return layers_ > 0; }

private:
    void node(const Field & f, int depth, std::string & out) {
        const Operator node = read_operator(in_, f);
        if (node.type == "Scan" && linear_attention(node, out)) return;
        const bool nested  = std::any_of(node.attributes.begin(), node.attributes.end(), [](const Attribute & a) { return a.graph.has_value(); });
        if (!nested) return in_.append(f.start, f.end - f.start, out);

        std::string edited;
        each(in_, f.body, f.end, [&](const Field & a) {
            if (a.number != 5 || a.wire != 2) return in_.append(a.start, a.end - a.start, edited);
            std::string attribute;
            each(in_, a.body, a.end, [&](const Field & v) {
                if (v.number == 6 && v.wire == 2) put_bytes(attribute, 6, graph(v, depth + 1));
                else in_.append(v.start, v.end - v.start, attribute);
            });
            put_bytes(edited, 5, attribute);
        });
        put_bytes(out, 1, edited);
    }

    // The Scan has [batch, heads, length, size], and LinearAttention [batch, length, heads * size]. The model made the first from
    // the second, and ONNX Runtime removes transpositions that undo each other.
    bool linear_attention(const Operator & scan, std::string & out) {
        const Attribute * body = scan.attribute("body");
        const auto        is   = [&](const char * name, const std::vector<int64_t> & expected) {
            const Attribute * a = scan.attribute(name);
            return a && a->integers == expected;
        };
        if (!body || !body->graph || scan.inputs.size() != 6 || scan.outputs.size() != 2 || scan.attributes.size() != 4) return false;
        if (scan.attribute("num_scan_inputs") == nullptr || scan.attribute("num_scan_inputs")->integer != 5) return false;
        if (!is("scan_input_axes", { 2, 2, 2, 2, 2 }) || !is("scan_output_axes", { 2 })) return false;
        const auto state = shapes_.find(scan.inputs[0]);
        if (state == shapes_.end() || state->second.size() != 4 || state->second[1] <= 0) return false;
        if (!is_gated_delta(formulas(in_, *body->graph))) return false;

        const int64_t     heads  = state->second[1];
        const std::string prefix = "tfcpp/gdn/" + std::to_string(layers_++) + "/";
        heads_.insert(heads);
        const auto put = [&](const char * type, const std::vector<std::string> & inputs, const std::vector<std::string> & outputs, const std::string & attributes) {
            std::string node;
            for (const auto & i : inputs) put_bytes(node, 1, i);
            for (const auto & o : outputs) put_bytes(node, 2, o);
            put_bytes(node, 3, prefix + type + "/" + outputs[0]);
            put_bytes(node, 4, type);
            node += attributes;
            put_bytes(out, 1, node);
        };
        const auto order = [](const std::vector<int64_t> & perm) {
            std::string attribute;
            put_integers(attribute, "perm", perm);
            return attribute;
        };
        constexpr std::array<const char *, 5> names{ "q", "k", "v", "beta", "g" };
        for (size_t i = 0; i < names.size(); ++i) {
            const std::string to = prefix + names[i];
            if (i < 3) {
                put("Transpose", { scan.inputs[i + 1] }, { to + "/turned" }, order({ 0, 2, 1, 3 }));
                put("Reshape", { to + "/turned", "tfcpp/gdn/joined" }, { to }, "");
            } else {
                put("Transpose", { scan.inputs[i + 1] }, { to }, order({ 0, 2, 1 }));
            }
        }
        std::string attributes;
        put_bytes(attributes, 7, "com.microsoft"); // the domain
        put_integer(attributes, "q_num_heads", heads);
        put_integer(attributes, "kv_num_heads", heads);
        put_string(attributes, "update_rule", "gated_delta");
        put_float(attributes, "scale", 1); // the model has it in q
        put("LinearAttention", { prefix + "q", prefix + "k", prefix + "v", scan.inputs[0], prefix + "g", prefix + "beta" }, { prefix + "y", scan.outputs[0] }, attributes);
        put("Reshape", { prefix + "y", "tfcpp/gdn/heads" + std::to_string(heads) }, { prefix + "y/split" }, "");
        put("Transpose", { prefix + "y/split" }, { scan.outputs[1] }, order({ 0, 2, 1, 3 }));
        return true;
    }

    Reader &                                    in_;
    std::map<std::string, std::vector<int64_t>> shapes_;
    std::set<int64_t>                           heads_;
    size_t                                      layers_  = 0;
};

} // namespace

std::optional<std::string> fuse_linear_attention(const Blob & model) {
    Reader      in(model);
    Rewriter    rewriter(in);
    std::string out;
    bool        contrib = false;
    each(in, 0, in.size(), [&](const Field & f) {
        if (f.number == 7 && f.wire == 2) return put_bytes(out, 7, rewriter.graph(f, 0));
        if (f.number == 8 && f.wire == 2) {
            each(in, f.body, f.end, [&](const Field & v) { contrib = contrib || (v.number == 1 && v.wire == 2 && text_of(in, v) == "com.microsoft"); });
        }
        in.append(f.start, f.end - f.start, out);
    });
    if (!rewriter.has_layers()) return std::nullopt;
    if (!contrib) put_bytes(out, 8, microsoft_operators());
    return out;
}

} // namespace transformers::onnx
