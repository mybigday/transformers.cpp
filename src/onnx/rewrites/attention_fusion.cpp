#include "onnx/rewrites/attention_fusion.h"

#include "onnx/graph_values.h"
#include "onnx/rewrites/causal_mask.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <set>

// Puts one operator where a graph computes attention step by step, as the exports of PyTorch do. ONNX Runtime itself does it
// only for CUDA. The mask of the graph becomes `attention_bias`, so that it need not be known what it stands for, and so do
// the sines and cosines of the rotary embedding: every kind of position works.
namespace transformers::onnx {

namespace {

// A tensor of queries, keys or values: [batch, heads, length, size], or [batch, length, heads, size] when `turned`
struct Heads {
    std::string name;
    bool        turned = false;
};

struct Attention {
    std::string              output;      // [batch, length, heads, size], or with `heads_first` [batch, heads, length, size]
    bool                     heads_first = false;
    std::string              joined; // `output` after a Reshape to [batch, length, heads * size], when nothing else reads it
    Heads                    q, k, v;
    std::string              past_key, past_value, present_key, present_value;
    bool                     grouped = false; // GroupQueryAttention, not MultiHeadAttention
    int64_t                  heads = 0, kv_heads = 0;
    double                   scale = 1, softcap = 0;
    struct Bias {
        std::string condition, name; // with a condition, `name` is a number that takes the place of the score
        bool        where = true;    // it does when the condition is true
        std::vector<std::pair<const char *, std::string>> scales; // Mul or Div with a number, that comes after it, last one first
    };
    std::vector<Bias> biases;
    std::string       lowest; // no score is less than this number, when there is one
};

class Matcher {
public:
    explicit Matcher(const Scope & scope) : scope_(scope) {}

    std::optional<Attention> match(size_t softmax) const {
        const Operator & s = scope_.nodes[softmax].op;
        Attention        a;
        const Attribute * axis = s.attribute("axis");
        if (!axis || (axis->integer != -1 && axis->integer != 2 && axis->integer != 3)) return std::nullopt;

        // Forward: the product with the values, and the order [batch, length, heads, size]
        std::string value = s.outputs.at(0);
        const auto  next  = [&]() -> const Operator * {
            const auto r = scope_.reader(value);
            return r ? &scope_.nodes[*r].op : nullptr;
        };
        const Operator * n = next();
        while (n && (n->type == "Cast" || n->type == "Reshape")) value = n->outputs[0], n = next();
        if (!n || n->type != "MatMul" || n->inputs[0] != value || n->inputs[1] == value) return std::nullopt;
        const std::string values = n->inputs[1];
        value                    = n->outputs[0];
        n                        = next();
        const bool merged        = n && n->type == "Reshape";
        if (merged) value = n->outputs[0], n = next();
        if (n && n->type == "Transpose" && is_perm(*n, { 0, 2, 1, 3 })) {
            a.output = n->outputs[0];
            value    = n->outputs[0];
            n        = next();
            if (n && n->type == "Reshape" && n->inputs[0] == value) a.joined = n->outputs[0];
        } else if (!merged) {
            a.output = value, a.heads_first = true;
        } else {
            return std::nullopt;
        }

        // Backward: from the scores to queries and keys
        const auto product = scores(s.inputs.at(0), a);
        if (!product) return std::nullopt;
        std::string q = product->inputs[0], k = product->inputs[1];
        scaled(q, a.scale);
        scaled(k, a.scale);
        const Operator * turn = scope_.maker(k, "Transpose");
        if (const Operator * split = turn ? nullptr : scope_.maker(k, "Reshape")) { // of all heads together, by newer exports
            turn                    = scope_.maker(split->inputs[0], "Transpose");
            const Operator * joined = turn && is_perm(*turn, { 0, 2, 1 }) ? scope_.maker(turn->inputs[0], "Reshape") : nullptr;
            const auto       size   = scope_.sizes(k);
            if (!joined || merged || !size || size->size() != 4) return std::nullopt;
            a.k.name = joined->inputs[0];
        } else if (turn) {
            a.k.name = turn->inputs[0];
            if (is_perm(*turn, { 0, 2, 3, 1 })) a.k.turned = true;
            else if (!is_perm(*turn, { 0, 1, 3, 2 }) && !(merged && is_perm(*turn, { 0, 2, 1 }))) return std::nullopt;
        } else {
            return std::nullopt;
        }
        scaled(a.k.name, a.scale);
        a.q.name = q;
        a.v.name = values;
        if (merged) {
            for (Heads * x : { &a.q, &a.k, &a.v }) {
                const Operator * r = scope_.maker(x->name, "Reshape");
                if (!r || x->turned) return std::nullopt;
                x->name = r->inputs[0];
            }
        }
        const auto qs = scope_.sizes(a.q.name), ks = scope_.sizes(a.k.name), vs = scope_.sizes(a.v.name);
        if (!qs || !ks || !vs || qs->size() != 4 || ks->size() != 4 || vs->size() != 4) return std::nullopt;
        a.heads = std::max((*qs)[1], std::max((*ks)[a.k.turned ? 2 : 1], (*vs)[1]));

        // Fewer heads for keys and values than for queries: each is repeated.
        const auto kr = repeated(a.k), vr = repeated(a.v);
        if (kr != vr) return std::nullopt;
        // GroupQueryAttention wants as many new keys as queries, so not those of an encoder.
        const auto       from_q = projection(a.q.name);
        const auto       same   = [&](const std::string & k) { return !from_q.input.empty() && projection(k).input == from_q.input; };
        const Operator * joined_k = scope_.maker(a.k.name, "Concat");
        const Operator * joined_v = scope_.maker(a.v.name, "Concat");
        const int64_t    each     = std::max({ (*qs)[3], (*ks)[3], (*vs)[3] });
        const bool       groups   = each > 0 && each % 8 == 0; // else GroupQueryAttention refuses
        if (!a.k.turned && joined_k && joined_v && is_growing(*joined_k) && is_growing(*joined_v) && groups && same(joined_k->inputs[1])) {
            a.past_key      = joined_k->inputs[0];
            a.past_value    = joined_v->inputs[0];
            a.present_key   = joined_k->outputs[0];
            a.present_value = joined_v->outputs[0];
            a.k.name        = joined_k->inputs[1];
            a.v.name        = joined_v->inputs[1];
        }
        for (const std::string & x : { a.past_key, a.past_value, a.k.name, a.v.name }) {
            const auto size = x.empty() ? std::nullopt : scope_.sizes(x);
            if (size && size->size() == 4) a.kv_heads = std::max(a.kv_heads, (*size)[a.k.turned && x == a.k.name ? 2 : 1]);
        }
        const auto from_k = projection(a.k.name);
        if (const int64_t size = std::max((*qs)[3], (*ks)[3]); size > 0) {
            if (a.heads <= 0 && from_q.size % size == 0) a.heads = from_q.size / size;
            if (a.kv_heads <= 0 && from_k.size % size == 0) a.kv_heads = from_k.size / size;
        }
        if (a.kv_heads <= 0 && !kr) a.kv_heads = a.heads;
        if (a.heads <= 0 && !kr) a.heads = a.kv_heads;
        // One head for all queries needs no repetition: the product does it.
        if (a.heads <= 0 || a.kv_heads <= 0 || a.heads % a.kv_heads != 0 || (a.heads != a.kv_heads && !kr && a.kv_heads != 1)) return std::nullopt;
        if (!a.joined.empty()) {
            const auto shape = scope_.dimensions(scope_.maker(a.joined)->inputs[1]);
            if (!shape || shape->size() != 3 || !is_rows((*shape)[0], 0, from_q.input) || !is_rows((*shape)[1], 1, from_q.input)) a.joined.clear();
        }
        // MultiHeadAttention cannot do these.
        a.grouped = !a.past_key.empty() || a.heads != a.kv_heads || a.softcap > 0;
        if (a.past_key.empty() && a.grouped && (a.k.turned || !groups || !same(a.k.name))) return std::nullopt;
        return a;
    }

    // [batch, length, heads * size] that a graph splits into [batch, length, heads, size]; empty when it is not certain.
    std::string unsplit(const std::string & name, int64_t heads) const {
        const Operator * split = scope_.maker(name, "Reshape");
        const auto       size  = split ? scope_.sizes(name) : std::nullopt;
        const auto       shape = split ? scope_.dimensions(split->inputs[1]) : std::nullopt;
        if (!size || size->size() != 4 || (*size)[3] <= 0 || !shape || shape->size() != 4) return "";
        for (const Operator * n = scope_.maker(split->inputs[0]);;) { // only what keeps the shape of the product
            if (!n) return "";
            if (n->type == "MatMul" || n->type == "MatMulNBits" || n->type == "MatMulInteger") break;
            if (n->type != "Add" && n->type != "Mul" && n->type != "Cast") return "";
            const Operator * next = scope_.maker(n->inputs[0]);
            n                     = (!next || next->type == "Constant") && n->inputs.size() > 1 ? scope_.maker(n->inputs[1]) : next;
        }
        const auto from = projection(split->inputs[0]);
        if (from.size != heads * (*size)[3] || !is_rows((*shape)[0], 0, from.input) || !is_rows((*shape)[1], 1, from.input)) return "";
        return split->inputs[0];
    }

private:
    // Whether a dimension in the shape for Reshape is the batch (0) or the length (1) of the tokens `x`. With 0, it stays as it is.
    static bool is_rows(const Dimension & d, int64_t axis, const std::string & x) {
        return d.number ? *d.number == 0 : !d.tensor.empty() && d.tensor == x && d.axis == axis;
    }

    static bool is_perm(const Operator & n, const std::vector<int64_t> & perm) {
        const Attribute * p = n.attribute("perm");
        return p && p->integers == perm;
    }

    // [batch, heads, length, size] that get longer
    static bool is_growing(const Operator & n) {
        const Attribute * axis = n.attribute("axis");
        return n.inputs.size() == 2 && axis && (axis->integer == 2 || axis->integer == -2);
    }

    // Takes away products with one number, and conversions.
    void scaled(std::string & name, double & scale, std::vector<std::pair<const char *, std::string>> * steps = nullptr) const {
        for (int i = 0; i < 8; ++i) {
            const Operator * n = scope_.maker(name);
            if (!n) return;
            if (n->type == "Cast") {
                name = n->inputs[0];
                continue;
            }
            const bool times = n->type == "Mul", by = n->type == "Div";
            if (!times && !by) return;
            if (const auto c = scope_.number(n->inputs[1])) {
                scale *= times ? *c : 1 / *c;
                if (steps) steps->push_back({ times ? "Mul" : "Div", n->inputs[1] });
                name = n->inputs[0];
            } else if (const auto d = times ? scope_.number(n->inputs[0]) : std::nullopt) {
                scale *= *d;
                if (steps) steps->push_back({ "Mul", n->inputs[0] });
                name = n->inputs[1];
            } else {
                return;
            }
        }
    }

    // Whether a value comes from the product of queries and keys, through scaling and masks
    bool is_scores(std::string name, int depth = 0) const {
        double ignored = 1;
        scaled(name, ignored);
        const Operator * n = scope_.maker(name);
        if (!n || depth > 12) return false;
        if (n->type == "MatMul") return true;
        if (n->type == "Reshape" || n->type == "Tanh") return is_scores(n->inputs[0], depth + 1);
        if (n->type == "Add" || n->type == "Max") return is_scores(n->inputs[0], depth + 1) || is_scores(n->inputs[1], depth + 1);
        return n->type == "Where" && (is_scores(n->inputs[1], depth + 1) || is_scores(n->inputs[2], depth + 1));
    }

    // From the input of Softmax back to that product: first the masks, then scale * QK or cap * tanh(scale * QK / cap).
    const Operator * scores(std::string name, Attention & a) const {
        bool       reshaped    = false;
        const auto conversions = [&] {
            const Operator * n = scope_.maker(name);
            for (; n && (n->type == "Reshape" || n->type == "Cast"); n = scope_.maker(name)) {
                reshaped = reshaped || n->type == "Reshape";
                name     = n->inputs[0];
            }
            return n;
        };
        double                                            after = 1;
        std::vector<std::pair<const char *, std::string>> scales;
        const Operator *                                  n = nullptr;
        for (;;) {
            conversions();
            scaled(name, after, &scales);
            n = conversions();
            if (n && n->type == "Max" && n->inputs.size() == 2 && a.lowest.empty() && scales.empty() && a.biases.empty()) {
                const auto low = scope_.number(n->inputs[1]);
                if (!low || *low > -1e4) return nullptr;
                a.lowest = n->inputs[1];
                name     = n->inputs[0];
                continue;
            }
            if (!n || (n->type != "Add" && n->type != "Where")) break;
            const size_t first = n->type == "Add" ? 0 : 1;
            const bool   left = is_scores(n->inputs[first]), right = is_scores(n->inputs[first + 1]);
            if (left == right) return nullptr;
            // In other shapes, such as [batch, windows, heads, rows, columns] of Swin, a mask would mean something else.
            const auto size = scope_.sizes(n->outputs[0]);
            if (size ? size->size() != 4 : reshaped) return nullptr;
            const std::string & other = n->inputs[left ? first + 1 : first];
            if (first == 1) {
                const auto value = scope_.number(other);
                if (!value || !std::isfinite(*value) || *value > -1e4) return nullptr;
            }
            a.biases.push_back({ first == 1 ? n->inputs[0] : "", other, right, scales });
            name = n->inputs[left ? first : first + 1];
        }
        if (after <= 0 || (!a.lowest.empty() && a.biases.empty())) return nullptr;
        if (const Operator * tanh = scope_.maker(name, "Tanh")) {
            a.softcap = after;
            name      = tanh->inputs[0];
            scaled(name, after);
        }
        a.scale *= after;
        n = conversions();
        return n && n->type == "MatMul" ? n : nullptr;
    }

    // The matrix multiplication that queries or keys come from: its input, and the size that it makes
    struct Projection {
        std::string input;
        int64_t     size = 0; // 0: not known, or only a part of it is used
    };

    Projection projection(const std::string & name) const {
        int left = 64;
        return projection(name, false, left);
    }

    Projection projection(const std::string & name, bool part, int & left) const {
        static const std::set<std::string> through{ "Transpose", "Reshape", "Cast", "SimplifiedLayerNormalization", "LayerNormalization", "RotaryEmbedding", "Slice", "Split", "Gather" };
        const Operator *                   n = scope_.maker(name);
        if (!n || --left < 0) return {};
        if (n->type == "MatMul" || n->type == "MatMulNBits" || n->type == "MatMulInteger" || n->type == "Gemm") {
            const Attribute * width   = n->attribute("N");
            const auto        weights = scope_.sizes(n->inputs[1]);
            Projection        out{ n->inputs[0], width ? width->integer : weights && weights->size() == 2 ? weights->back() : 0 };
            if (part) out.size = 0;
            if (const Operator * rounded = scope_.maker(out.input, "DynamicQuantizeLinear")) out.input = rounded->inputs[0];
            return out;
        }
        if (through.count(n->type)) return projection(n->inputs[0], part || n->type == "Slice" || n->type == "Split" || n->type == "Gather", left);
        if (n->type != "Add" && n->type != "Mul" && n->type != "Concat") return {};
        for (const auto & i : n->inputs) { // the others are biases and rotary embeddings
            if (auto out = projection(i, part || n->type == "Concat", left); !out.input.empty()) return out;
        }
        return {};
    }

    // Undoes repeat_kv: Unsqueeze, Expand and Reshape.
    bool repeated(Heads & x) const {
        const Operator * r = scope_.maker(x.name, "Reshape");
        const Operator * e = r ? scope_.maker(r->inputs[0], "Expand") : nullptr;
        const Operator * u = e ? scope_.maker(all_of(e->inputs[0]), "Unsqueeze") : nullptr;
        if (!u || x.turned) return false;
        const auto axis = u->inputs.size() > 1 ? scope_.number(u->inputs[1]) : std::nullopt;
        const auto old  = u->attribute("axes");
        if (!(axis ? *axis == 2 : old && old->integers == std::vector<int64_t>{ 2 })) return false;
        x.name = all_of(u->inputs[0]);
        return true;
    }

    // Without the x[:, :] of some exports, that takes everything
    std::string all_of(std::string name) const {
        for (int i = 0; i < 8; ++i) {
            const Operator * n = scope_.maker(name, "Slice");
            if (!n || n->inputs.size() < 3) break;
            const auto start = scope_.numbers(n->inputs[1]), end = scope_.numbers(n->inputs[2]), step = n->inputs.size() > 4 ? scope_.numbers(n->inputs[4]) : Numbers{ 1.0 };
            const auto is    = [](const std::optional<Numbers> & all, const auto & ok) { return all && std::all_of(all->begin(), all->end(), [&](const auto & v) { return v && ok(*v); }); };
            if (!is(start, [](double v) { return v == 0; }) || !is(end, [](double v) { return v >= 2147483647.0; }) || !is(step, [](double v) { return v == 1; })) break;
            name = n->inputs[0];
        }
        return name;
    }

    const Scope & scope_;
};

class Fuser {
public:
    Fuser(Reader & in, const ReadData & read, bool only_causal) : in_(in), read_(read), only_causal_(only_causal) {}

    std::optional<std::string> graph(const Field & message, const Scope * parent, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        Scope scope(in_, message, parent);

        bool changed = false;
        for (auto & node : scope.nodes) {
            if (node.op.type != "If") continue;
            std::string edited;
            bool        inside = false;
            // The fields are in the model, where `read_operator` found them.
            for (const auto & a : node.op.attributes) {
                if (!a.graph) continue;
                auto        branch = graph(*a.graph, &scope, depth + 1);
                std::string bytes, attribute;
                inside = inside || branch;
                in_.append(a.graph->body, a.graph->end - a.graph->body, bytes);
                put_bytes(attribute, 1, a.name);
                put_bytes(attribute, 6, branch ? *branch : bytes);
                put_varint(attribute, 20 << 3); // type: GRAPH
                put_varint(attribute, 5);
                put_bytes(edited, 5, attribute);
            }
            if (!inside) continue;
            const std::string old = std::move(node.bytes);
            node.bytes            = without_attributes(old) + edited;
            changed               = true;
        }

        const size_t  before = found_;
        const Matcher matcher(scope);
        ++scopes_;
        prelude_.clear();
        rotations_.clear();
        constants_.clear();
        causal_.clear();
        RotationMatcher rotary(scope, read_);
        std::vector<Attention> all;
        std::set<std::string>  replaced;
        for (size_t i = 0; i < scope.nodes.size(); ++i) {
            if (scope.nodes[i].op.type != "Softmax") continue;
            if (auto a = matcher.match(i)) all.push_back(std::move(*a));
        }
        if (only_causal_) {
            const auto shows_later = [&](const Attention & a) { return a.grouped && !causal(scope, a); };
            // Layers whose caches have other lengths than those of the rest would not work with the same mask.
            const bool none = std::any_of(all.begin(), all.end(), [&](const Attention & a) { return !a.past_key.empty() && shows_later(a); });
            all.erase(std::remove_if(all.begin(), all.end(), [&](const Attention & a) { return (none && !a.past_key.empty()) || shows_later(a); }), all.end());
        }
        std::map<std::string, std::string> shapes; // of the longer caches
        for (const auto & a : all) {
            emit(scope, matcher, rotary, a, shapes);
            for (const auto * o : { a.joined.empty() ? &a.output : &a.joined, &a.present_key, &a.present_value }) {
                if (!o->empty()) replaced.insert(*o);
            }
        }
        if (!all.empty()) {
            std::vector<GraphNode> nodes = std::move(added_);
            added_.clear();
            for (const auto & n : scope.nodes) {
                if (std::any_of(n.op.outputs.begin(), n.op.outputs.end(), [&](const std::string & o) { return replaced.count(o); })) continue;
                const auto shape = n.op.type == "Shape" && n.op.attributes.empty() ? shapes.find(n.op.inputs[0]) : shapes.end();
                if (shape != shapes.end()) put("Identity", { shape->second }, { n.op.outputs[0] }); // a mask cut by it would wait for its own attention
                else nodes.push_back(n);
            }
            if (depth == 0) lengths(scope, all, nodes);
            for (auto & n : added_) nodes.push_back(std::move(n));
            added_.clear();
            if (auto sorted = in_order(scope, std::move(nodes))) {
                scope.nodes = std::move(*sorted);
                changed     = true;
            } else { // a mask that depends on the attention that it is for
                found_ = before;
                constants_.clear();
            }
        }
        if (!changed) return std::nullopt;

        std::string           out;
        std::set<std::string> used = scope.outputs; // an initializer can also be the default of an input
        for (const auto & [name, info] : scope.inputs) used.insert(name);
        for (const auto & n : scope.nodes) {
            put_bytes(out, 1, n.bytes);
            used.merge(reads(n));
        }
        each(in_, message.body, message.end, [&](const Field & f) {
            if (f.number == 1 || (f.number == 5 && f.wire == 2 && !used.count(tensor_name(f)))) return; // ONNX Runtime warns about each that nobody reads
            in_.append(f.start, f.end - f.start, out);
        });
        for (const auto & [name, tensor] : constants_) {
            if (used.count(name)) put_bytes(out, 5, tensor);
        }
        constants_.clear();
        return out;
    }

private:
    static std::string without_attributes(const std::string & node) {
        const auto  blob = memory_blob(node.data(), node.size());
        Reader      in(*blob);
        std::string out;
        each(in, 0, in.size(), [&](const Field & f) {
            if (f.number != 5) in.append(f.start, f.end - f.start, out);
        });
        return out;
    }

    std::string put(const char * type, std::vector<std::string> inputs, std::vector<std::string> outputs, const std::string & attributes = "") {
        GraphNode node;
        node.op.type    = type;
        node.op.inputs  = std::move(inputs);
        node.op.outputs = std::move(outputs);
        for (const auto & i : node.op.inputs) put_bytes(node.bytes, 1, i);
        for (const auto & o : node.op.outputs) put_bytes(node.bytes, 2, o);
        put_bytes(node.bytes, 3, "tfcpp/" + std::string(type) + "/" + node.op.outputs[0]);
        put_bytes(node.bytes, 4, type);
        node.bytes += attributes;
        added_.push_back(std::move(node));
        return added_.back().op.outputs[0];
    }

    std::string list(const std::vector<int64_t> & values) {
        std::string name = "tfcpp/list";
        for (const auto v : values) name += "/" + std::to_string(v);
        name += "/" + std::to_string(scopes_);
        if (!constants_.count(name)) constants_[name] = int64_tensor(name, values);
        return name;
    }

    // Makes [batch, length, heads * size], and gives its name: `to`, or one that is there already.
    std::string joined(const Scope & scope, const Matcher & matcher, RotationMatcher & rotary, const Heads & x, int64_t heads, const std::string & to) {
        if (const auto r = x.turned ? std::nullopt : rotary.match(x.name)) {
            const std::string straight = unturned(scope, matcher, { r->x, false }, heads, to + "/straight");
            const Angles &    angles   = angles_of(*r, straight);
            std::string       attributes;
            put_bytes(attributes, 7, "com.microsoft"); // the domain
            put_integer(attributes, "num_heads", heads);
            if (r->part) put_integer(attributes, "rotary_embedding_dim", r->rotated);
            return put("RotaryEmbedding", { straight, angles.rows, angles.cos, angles.sin }, { to }, attributes);
        }
        return unturned(scope, matcher, x, heads, to);
    }

    std::string unturned(const Scope & scope, const Matcher & matcher, const Heads & x, int64_t heads, const std::string & to) {
        std::string       name = x.name;
        const Operator *  t    = scope.maker(name, "Transpose");
        const Attribute * perm = t ? t->attribute("perm") : nullptr;
        if (!x.turned) {
            if (perm && perm->integers == std::vector<int64_t>{ 0, 2, 1, 3 }) {
                name = t->inputs[0];
            } else {
                std::string order;
                put_integers(order, "perm", { 0, 2, 1, 3 });
                name = put("Transpose", { name }, { to + "/turned" }, order);
            }
        }
        if (const std::string whole = matcher.unsplit(name, heads); !whole.empty()) return whole;
        return put("Reshape", { name, list({ 0, 0, -1 }) }, { to });
    }

    struct Angles {
        std::string rows, cos, sin; // which row of the tables each position has, as [batch, length]
    };

    // The inputs of RotaryEmbedding, which layers share. The graph has cosines for each position already, so these are the tables,
    // and positions are only the numbers of their rows.
    const Angles & angles_of(const Rotation & r, const std::string & x) {
        const auto [it, added] = rotations_.try_emplace(r.made);
        Angles & a             = it->second;
        if (!added) return a;
        const std::string prefix = "tfcpp/rotary/" + std::to_string(scopes_) + "/" + std::to_string(rotations_.size()) + "/";
        const auto        table  = [&](std::string from, const std::string & to) {
            if (!r.rows.empty()) from = put("Gather", { from, r.rows }, { to + "/rows" });
            put("Reshape", { from, list({ -1, r.rotated }) }, { to + "/all" });
            return put("Slice", { to + "/all", list({ 0 }), list({ r.rotated / 2 }), list({ 1 }) }, { to });
        };
        a.cos = table(r.cos, prefix + "cos");
        a.sin = table(r.sin, prefix + "sin");
        std::string axis;
        put_integer(axis, "axis", 0);
        const std::string count = put("Squeeze", { size_of(a.cos, 0, prefix + "count") }, { prefix + "count/number" });
        const std::string zero = put("Squeeze", { list({ 0 }) }, { prefix + "zero" }), one = put("Squeeze", { list({ 1 }) }, { prefix + "one" });
        const std::string length = size_of(x, 1, prefix + "length"), batch = size_of(x, 0, prefix + "batch");
        put("Range", { zero, count, one }, { prefix + "range" });
        put("Concat", { list({ -1 }), length }, { prefix + "shape" }, axis);
        put("Reshape", { prefix + "range", prefix + "shape" }, { prefix + "each" });
        put("Concat", { batch, length }, { prefix + "all" }, axis);
        a.rows = put("Expand", { prefix + "each", prefix + "all" }, { prefix + "rows" });
        return a;
    }

    // One dimension of a tensor, as a list
    std::string size_of(const std::string & name, int64_t axis, const std::string & to) {
        put("Shape", { name }, { to + "/shape" });
        return put("Gather", { to + "/shape", list({ axis }) }, { to });
    }

    void emit(const Scope & scope, const Matcher & matcher, RotationMatcher & rotary, const Attention & a, std::map<std::string, std::string> & shapes) {
        const std::string prefix = "tfcpp/attention/" + std::to_string(found_++) + "/";
        const std::string q      = joined(scope, matcher, rotary, a.q, a.heads, prefix + "q");

        std::string attributes;
        put_bytes(attributes, 7, "com.microsoft"); // the domain
        put_integer(attributes, "num_heads", a.heads);
        put_float(attributes, "scale", static_cast<float>(a.scale));
        const std::string out = a.joined.empty() ? prefix + "output" : a.joined;
        if (a.grouped) {
            const std::string k = joined(scope, matcher, rotary, a.k, a.kv_heads, prefix + "k"), v = joined(scope, matcher, rotary, a.v, a.kv_heads, prefix + "v");
            put_integer(attributes, "kv_num_heads", a.kv_heads);
            // The mask says what is seen. With 1, ONNX Runtime skips later tokens too, and has faster code.
            put_integer(attributes, "causal", causal(scope, a));
            if (a.softcap > 0) put_float(attributes, "softcap", static_cast<float>(a.softcap));
            const Lengths & l = lengths_of(scope, a, q);
            for (const auto * present : { &a.present_key, &a.present_value }) {
                const auto size = present->empty() ? std::nullopt : scope.sizes(*present);
                if (!size || size->size() != 4 || (*size)[3] <= 0) continue;
                std::string axis;
                put_integer(axis, "axis", 0);
                shapes[*present] = put("Concat", { l.batch, list({ a.kv_heads }), l.all, list({ (*size)[3] }) }, { prefix + (present == &a.present_key ? "key" : "value") + "/shape" }, axis);
            }
            put("GroupQueryAttention", { q, k, v, a.past_key, a.past_value, l.last, l.total, "", "", "", l.mask }, a.past_key.empty() ? std::vector<std::string>{ out } : std::vector<std::string>{ out, a.present_key, a.present_value }, attributes);
        } else {
            // The keys of an encoder are often there already as [batch, heads, length, size].
            const auto made = [&](const Heads & x) { return x.turned || scope.maker(x.name, "Transpose") || rotary.match(x.name); };
            const bool join = made(a.k) && made(a.v);
            const std::string k = join ? joined(scope, matcher, rotary, a.k, a.heads, prefix + "k") : a.k.name, v = join ? joined(scope, matcher, rotary, a.v, a.heads, prefix + "v") : a.v.name;
            std::string       mask;
            if (!a.biases.empty()) {
                const std::string key  = "cross " + std::to_string(join) + mask_key(a);
                const auto        seen = prelude_.find(key);
                if (seen != prelude_.end()) {
                    mask = seen->second.mask;
                } else {
                    const std::string rows = size_of(q, 1, prefix + "rows"), columns = size_of(k, join ? 1 : 2, prefix + "columns");
                    mask = expanded(scope, a, rows, columns, prefix);
                    prelude_[key].mask = mask;
                }
            }
            put("MultiHeadAttention", { q, k, v, "", "", mask }, { out }, attributes);
        }
        if (a.heads_first) {
            std::string order;
            put_integers(order, "perm", { 0, 2, 1, 3 });
            put("Reshape", { out, list({ 0, 0, a.heads, -1 }) }, { out + "/split" });
            put("Transpose", { out + "/split" }, { a.output }, order);
        } else if (a.joined.empty()) {
            put("Reshape", { out, list({ 0, 0, a.heads, -1 }) }, { a.output });
        }
    }

    bool causal(const Scope & scope, const Attention & a) {
        if (a.past_key.empty() || a.biases.size() != 1 || !a.lowest.empty()) return false;
        const auto & b = a.biases[0];
        if (!b.condition.empty() || !b.scales.empty()) return false;
        const auto [it, added] = causal_.try_emplace(a.past_key + "|" + uncut(scope, b.name));
        if (added) it->second = CausalMask(scope, a.past_key).hides_later(b.name);
        return it->second;
    }

    struct Lengths {
        std::string last, total, mask; // for the operator
        std::string batch, all;        // lists of one int64
    };

    static std::string mask_key(const Attention & a) {
        std::string key;
        for (const auto & b : a.biases) key += "|" + key_of(b);
        return key + "|" + a.lowest;
    }

    static std::string key_of(const Attention::Bias & b) {
        std::string key = b.condition + (b.where ? "?" : ":") + b.name;
        for (const auto & [type, by] : b.scales) key += std::string(" ") + type + " " + by;
        return key;
    }

    // The lengths and the mask for GroupQueryAttention, which layers of the same length share
    const Lengths & lengths_of(const Scope & scope, const Attention & a, const std::string & q) {
        const bool        cached = !a.past_key.empty();
        const Info *      past   = cached ? scope.input(a.past_key) : nullptr;
        const std::string name = past && past->dimensions.size() == 4 ? past->dimensions[2] : "";
        std::string       key  = name.empty() ? a.past_key : "past " + name;
        for (auto b : a.biases) { // each layer can cut the same mask for itself
            if (b.condition.empty()) b.name = uncut(scope, b.name);
            key += "|" + key_of(b);
        }
        key += "|" + a.lowest;
        if (a.biases.empty()) key += q;
        const auto [it, added] = prelude_.try_emplace(key);
        Lengths & l            = it->second;
        if (!added) return l;
        const std::string prefix = "tfcpp/attention/lengths" + std::to_string(found_) + "/";
        const std::string rows = size_of(q, 1, prefix + "rows"), batch = size_of(q, 0, prefix + "batch");
        const std::string total = cached ? put("Add", { size_of(a.past_key, 2, prefix + "past"), rows }, { prefix + "columns" }) : rows;
        l.batch = batch;
        l.all   = total;
        std::string to_int32;
        put_integer(to_int32, "to", 6);
        l.total = put("Cast", { total }, { prefix + "total" }, to_int32);
        put("Sub", { total, list({ 1 }) }, { prefix + "before" });
        put("Expand", { prefix + "before", batch }, { prefix + "each" });
        l.last = put("Cast", { prefix + "each" }, { prefix + "last" }, to_int32);
        if (!a.biases.empty()) l.mask = expanded(scope, a, rows, total, prefix);
        return l;
    }

    // The mask before Slice(mask, 0, length, 3), whose length can come from the keys of the same layer
    static std::string uncut(const Scope & scope, const std::string & mask) {
        const Operator * n = scope.maker(mask, "Slice");
        if (!n || n->inputs.size() < 4) return mask;
        const auto start = scope.number(n->inputs[1]), axis = scope.number(n->inputs[3]), step = n->inputs.size() > 4 ? scope.number(n->inputs[4]) : 1;
        return start == 0.0 && step == 1.0 && (axis == 3.0 || axis == -1.0) ? n->inputs[0] : mask;
    }

    // Everything that is added to the scores, as [batch or 1, heads or 1, rows, columns]
    std::string expanded(const Scope & scope, const Attention & a, const std::string & rows, const std::string & columns, const std::string & prefix) {
        std::string sum;
        size_t      count = 0;
        for (const auto & b : a.biases) {
            const std::string to   = prefix + "mask" + std::to_string(count++);
            std::string       bias = b.name;
            if (b.condition.empty()) {
                if (const std::string whole = uncut(scope, bias); whole != bias) bias = put("Slice", { whole, list({ 0 }), columns, list({ 3 }) }, { to });
            } else {
                put("Sub", { b.name, b.name }, { to + "/zero" });
                bias = b.where ? put("Where", { b.condition, b.name, to + "/zero" }, { to }) : put("Where", { b.condition, to + "/zero", b.name }, { to });
            }
            for (size_t i = b.scales.size(); i-- > 0;) bias = put(b.scales[i].first, { bias, b.scales[i].second }, { to + "/scaled" + std::to_string(i) });
            sum = sum.empty() ? bias : put("Add", { sum, bias }, { to + "/sum" });
        }
        if (!a.lowest.empty()) sum = put("Max", { sum, a.lowest }, { prefix + "limited" }); // two masks together can be -inf
        std::string axis;
        put_integer(axis, "axis", 0);
        put("Concat", { list({ 1, 1 }), rows, columns }, { prefix + "shape" }, axis);
        return put("Expand", { sum, prefix + "shape" }, { prefix + "mask" });
    }

    // When caches are in place, they are longer than what is in use. So graphs that take the length from their shape get it from
    // the attention mask, which covers the tokens before and the new ones.
    void lengths(const Scope & scope, const std::vector<Attention> & all, std::vector<GraphNode> & nodes) {
        std::set<std::string> pasts;
        for (const auto & a : all) {
            for (const auto * p : { &a.past_key, &a.past_value }) {
                const auto it = scope.inputs.find(*p);
                if (it != scope.inputs.end() && it->second.shape.size() == 4 && it->second.shape[2] < 0) pasts.insert(*p);
            }
        }
        const auto  mask = scope.inputs.find("attention_mask");
        std::string tokens;
        for (const auto & [name, rank] : std::map<std::string, size_t>{ { "input_ids", 2 }, { "inputs_embeds", 3 } }) {
            const auto it = scope.inputs.find(name);
            if (it != scope.inputs.end() && it->second.shape.size() == rank) tokens = name;
        }
        // Not every new token has to come with the ids, as the voice for Pocket TTS does not, but each has a position.
        const auto positions = scope.inputs.find("position_ids");
        if (positions != scope.inputs.end() && positions->second.shape.size() == 2) tokens = "position_ids";
        if (pasts.empty() || mask == scope.inputs.end() || mask->second.shape.size() != 2 || tokens.empty()) return;

        const std::string prefix = "tfcpp/attention/cache/";
        bool              ready  = false;
        for (GraphNode & node : nodes) {
            if (node.op.type != "Shape" || !node.op.attributes.empty() || !pasts.count(node.op.inputs[0])) continue;
            const Info & info = scope.inputs.at(node.op.inputs[0]);
            if (info.shape[1] <= 0 || info.shape[3] <= 0) continue;
            if (!ready) {
                ready = true;
                size_of("attention_mask", 0, prefix + "batch");
                size_of("attention_mask", 1, prefix + "all");
                size_of(tokens, 1, prefix + "new");
                put("Sub", { prefix + "all", prefix + "new" }, { prefix + "length" });
            }
            std::string axis;
            put_integer(axis, "axis", 0);
            put("Concat", { prefix + "batch", list({ info.shape[1] }), prefix + "length", list({ info.shape[3] }) }, { node.op.outputs[0] }, axis);
            node = std::move(added_.back());
            added_.pop_back();
        }
    }

    // Without nodes that nobody reads, and each after what it reads. Nothing when that is not possible.
    std::optional<std::vector<GraphNode>> in_order(const Scope & scope, std::vector<GraphNode> nodes) {
        std::map<std::string, size_t> makers;
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (const auto & o : nodes[i].op.outputs) {
                if (!o.empty()) makers[o] = i;
            }
        }
        std::vector<std::vector<size_t>> needs(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (const auto & r : reads(nodes[i])) {
                if (const auto it = makers.find(r); it != makers.end()) needs[i].push_back(it->second);
            }
            std::sort(needs[i].begin(), needs[i].end());
        }
        // Depth first from the outputs, without recursion: graphs can be deep.
        std::vector<GraphNode>   out;
        std::vector<char>   state(nodes.size()); // 1: open, 2: done
        std::vector<size_t> open;
        std::vector<size_t> roots;
        for (const auto & o : scope.outputs) {
            if (const auto it = makers.find(o); it != makers.end()) roots.push_back(it->second);
        }
        std::sort(roots.begin(), roots.end());
        for (const size_t root : roots) {
            open.push_back(root);
            while (!open.empty()) {
                const size_t i = open.back();
                if (state[i] == 2) {
                    open.pop_back();
                    continue;
                }
                state[i]  = 1;
                bool wait = false;
                for (const size_t n : needs[i]) {
                    if (state[n] == 1) return std::nullopt;
                    if (state[n] == 0) {
                        open.push_back(n);
                        wait = true;
                        break;
                    }
                }
                if (wait) continue;
                state[i] = 2;
                open.pop_back();
                out.push_back(std::move(nodes[i]));
            }
        }
        return out;
    }

    std::string tensor_name(const Field & tensor) {
        std::string name;
        each(in_, tensor.body, tensor.end, [&](const Field & f) {
            if (f.number == 8 && f.wire == 2) name = text_of(in_, f);
        });
        return name;
    }

    static std::set<std::string> reads(const GraphNode & node) {
        std::set<std::string> out(node.op.inputs.begin(), node.op.inputs.end());
        if (std::any_of(node.op.attributes.begin(), node.op.attributes.end(), [](const Attribute & a) { return a.graph.has_value(); })) nested_reads(node.bytes, out);
        return out;
    }

    // All that the graphs inside of a node read, and return: some of it is from outside.
    static void nested_reads(const std::string & node, std::set<std::string> & out) {
        const auto blob = memory_blob(node.data(), node.size());
        Reader     in(*blob);
        const Operator n = read_operator(in, Field{ 1, 2, 0, 0, in.size(), 0 });
        for (const auto & a : n.attributes) {
            if (a.graph) graph_reads(in, *a.graph, out);
        }
    }

    Reader &                           in_;
    const ReadData &                   read_;
    const bool                         only_causal_;
    size_t                             found_  = 0;
    size_t                             scopes_ = 0;
    std::map<std::string, Lengths>     prelude_;
    std::map<std::string, bool>        causal_; // by the past and the mask
    std::map<std::string, Angles>      rotations_;
    std::vector<GraphNode>                  added_;
    std::map<std::string, std::string> constants_;
};

} // namespace

std::optional<std::string> fuse_attention(const Blob & model, const ReadData & read, bool only_causal) {
    Reader                     in(model);
    Fuser                      fuser(in, read, only_causal);
    std::string                out;
    std::optional<std::string> graph;
    bool                       contrib = false;
    each(in, 0, in.size(), [&](const Field & f) {
        if (f.number == 7 && f.wire == 2) {
            graph = fuser.graph(f, nullptr, 0);
            if (graph) return put_bytes(out, 7, *graph);
        }
        if (f.number == 8 && f.wire == 2) {
            each(in, f.body, f.end, [&](const Field & v) { contrib = contrib || (v.number == 1 && v.wire == 2 && text_of(in, v) == "com.microsoft"); });
        }
        in.append(f.start, f.end - f.start, out);
    });
    if (!graph) return std::nullopt;
    if (!contrib) put_bytes(out, 8, microsoft_operators());
    return out;
}

} // namespace transformers::onnx
