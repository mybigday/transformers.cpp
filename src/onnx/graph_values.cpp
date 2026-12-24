#include "onnx/graph_values.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace transformers::onnx {

namespace {

// The values of a small tensor of the types that shapes and scales have
std::optional<Numbers> read_numbers(Reader & in, uint64_t pos, uint64_t end) {
    constexpr size_t     kMost = 16;
    int64_t              type = 0;
    bool                 external = false;
    std::vector<int64_t> dims, integers;
    std::string          raw;
    bool                 long_raw = false;
    each(in, pos, end, [&](const Field & f) {
        if (f.number == 1) read_integers(in, f, dims);
        if (f.number == 2 && f.wire == 0) type = static_cast<int64_t>(f.value);
        if (f.number == 14 && f.wire == 0) external = f.value == 1;
        if (f.number == 9 && f.wire == 2) {
            long_raw = f.end - f.body > kMost * 8;
            if (!long_raw) raw = text_of(in, f);
        }
        if (f.number == 4 && f.wire == 2 && f.end - f.body <= kMost * 4) raw += text_of(in, f); // float_data
        if (f.number == 4 && f.wire == 5) raw += text_of(in, f);
        if ((f.number == 5 || f.number == 7) && f.end - f.body <= kMost * 10) read_integers(in, f, integers);
    });
    double count = 1;
    for (const auto d : dims) count *= static_cast<double>(d);
    if (external || long_raw || count > static_cast<double>(kMost)) return std::nullopt;
    Numbers    out;
    const auto read = [&](auto zero) {
        using T = decltype(zero);
        for (size_t at = 0; at + sizeof(T) <= raw.size(); at += sizeof(T)) {
            T v;
            std::memcpy(&v, raw.data() + at, sizeof(T));
            out.emplace_back(static_cast<double>(v));
        }
    };
    if (type == 1) read(0.0f);
    else if (type == 11) read(0.0);
    else if (type == 6) read(int32_t{ 0 });
    else if (type == 7) read(int64_t{ 0 });
    else if (type == 10 && raw.size() == 2) {
        const uint32_t h = static_cast<uint8_t>(raw[0]) | static_cast<uint32_t>(static_cast<uint8_t>(raw[1])) << 8;
        const int      e = static_cast<int>(h >> 10 & 31);
        const double   m = h & 1023;
        if (e == 31) return std::nullopt;
        out.emplace_back((h & 0x8000 ? -1 : 1) * (e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24)));
    }
    if (out.empty() && (type == 6 || type == 7)) {
        for (const auto v : integers) out.emplace_back(static_cast<double>(v));
    }
    if (static_cast<double>(out.size()) != count) return std::nullopt;
    for (auto & v : out) {
        if (std::isnan(*v)) v.reset();
    }
    return out;
}

} // namespace

Numbers to_numbers(const std::vector<int64_t> & integers) {
    Numbers out;
    for (const auto i : integers) out.emplace_back(static_cast<double>(i));
    return out;
}

Scope::Scope(Reader & in, const Field & message, const Scope * parent) : in_(in), parent_(parent) {
    each(in, message.body, message.end, [&](const Field & f) {
        if (f.wire != 2) return;
        if (f.number == 1) {
            nodes.push_back({ read_operator(in, f), in.string(f.body, f.end - f.body) });
        } else if (f.number == 5) {
            each(in, f.body, f.end, [&](const Field & v) {
                if (v.number == 8 && v.wire == 2) constants_[text_of(in, v)] = f;
            });
        } else if (f.number == 11) {
            Info info         = read_info(in, f);
            inputs[info.name] = std::move(info);
        } else if (f.number == 12) {
            outputs.insert(read_info(in, f).name);
        }
    });
    for (size_t i = 0; i < nodes.size(); ++i) {
        // Below, nodes of these types have their inputs without a check, and all have an output. Broken ones are of no type.
        static const std::map<std::string, size_t> least{ { "MatMul", 2 }, { "MatMulNBits", 2 }, { "MatMulInteger", 2 }, { "Gemm", 2 }, { "Add", 2 }, { "Mul", 2 }, { "Div", 2 }, { "Max", 2 }, { "Where", 3 }, { "Reshape", 2 }, { "Concat", 1 }, { "Constant", 0 }, { "ConstantOfShape", 0 } };
        Operator &                                 op    = nodes[i].op;
        const auto                                 it    = least.find(op.type);
        if (op.outputs.empty() || op.inputs.size() < (it == least.end() ? 1 : it->second)) op.type.clear();
        for (const auto & o : op.outputs) makers_[o] = i;
        for (const auto & v : nodes[i].op.inputs) readers_[v].push_back(i);
    }
}

const Operator * Scope::maker(const std::string & name) const {
    const auto it = makers_.find(name);
    if (it != makers_.end()) return &nodes[it->second].op;
    return parent_ && !constants_.count(name) && !inputs.count(name) ? parent_->maker(name) : nullptr;
}

const Operator * Scope::maker(const std::string & name, const char * type) const {
    const Operator * n = maker(name);
    return n && n->type == type ? n : nullptr;
}

std::optional<size_t> Scope::reader(const std::string & name) const {
    const auto it = readers_.find(name);
    if (it == readers_.end() || it->second.size() != 1 || outputs.count(name)) return std::nullopt;
    return it->second[0];
}

const Info * Scope::input(const std::string & name) const {
    const auto it = inputs.find(name);
    if (it != inputs.end()) return &it->second;
    return parent_ && !makers_.count(name) ? parent_->input(name) : nullptr;
}

std::optional<Numbers> Scope::numbers(const std::string & name, int depth) const {
    if (const auto it = constants_.find(name); it != constants_.end()) return read_numbers(in_, it->second.body, it->second.end);
    const auto it = makers_.find(name);
    if (it == makers_.end()) return parent_ && !inputs.count(name) ? parent_->numbers(name, depth) : std::nullopt;
    if (depth > 24) return std::nullopt;
    const Operator & n    = nodes[it->second].op;
    const auto       from = [&](size_t i) { return i < n.inputs.size() ? numbers(n.inputs[i], depth + 1) : std::nullopt; };
    if (n.type == "Constant") {
        const Attribute * v = n.attribute("value");
        return v && v->tensor ? read_numbers(in_, v->tensor->body, v->tensor->end) : std::nullopt;
    }
    if (n.type == "Cast" || n.type == "Identity" || n.type == "Reshape" || n.type == "Squeeze") return from(0);
    if (n.type == "ConstantOfShape") { // one number, for a shape without dimensions
        const auto        shape = from(0);
        const Attribute * v     = n.attribute("value");
        if (!shape || !shape->empty()) return std::nullopt;
        return !v ? Numbers{ 0.0 } : v->tensor ? read_numbers(in_, v->tensor->body, v->tensor->end) : std::nullopt;
    }
    if (n.type == "Unsqueeze") { // one number becomes a list, in shapes
        const auto x = from(0);
        return x ? x : Numbers{ std::nullopt };
    }
    if (n.type == "Where") return from(2); // 1 instead of -1 in shapes for Expand
    if (n.type == "Shape") {
        const auto        s     = sizes(n.inputs[0], depth + 1);
        const Attribute * start = n.attribute("start"), *end = n.attribute("end");
        const int64_t     first = start ? start->integer : 0, to = end ? end->integer : s ? static_cast<int64_t>(s->size()) : -1;
        if (first < 0 || to < first || to > 16) return std::nullopt;
        Numbers out(static_cast<size_t>(to - first));
        for (size_t i = 0; i < out.size(); ++i) {
            const size_t at = i + static_cast<size_t>(first);
            if (s && at < s->size() && (*s)[at] >= 0) out[i] = static_cast<double>((*s)[at]);
        }
        return out;
    }
    if (n.type == "Gather") {
        const auto x = from(0), at = from(1);
        if (!at) return std::nullopt;
        Numbers out;
        for (const auto & i : *at) {
            const double k = !x || !i ? -1 : *i < 0 ? *i + static_cast<double>(x->size()) : *i;
            out.push_back(k >= 0 && x && k < static_cast<double>(x->size()) ? (*x)[static_cast<size_t>(k)] : std::nullopt);
        }
        return out;
    }
    if (n.type == "Slice") {
        const auto x = from(0), a = from(1), b = from(2);
        if (!x || !a || !b || a->size() != 1 || b->size() != 1 || !(*a)[0] || !(*b)[0] || n.inputs.size() > 4) return std::nullopt;
        const double size = static_cast<double>(x->size());
        const auto   at   = [&](double v) { return static_cast<ptrdiff_t>(std::clamp(v < 0 ? v + size : v, 0.0, size)); };
        const auto   s = at(*(*a)[0]), e = std::max(s, at(*(*b)[0]));
        return Numbers(x->begin() + s, x->begin() + e);
    }
    if (n.type == "Concat") {
        Numbers out;
        for (size_t i = 0; i < n.inputs.size(); ++i) {
            const auto x = from(i);
            if (!x) return std::nullopt;
            out.insert(out.end(), x->begin(), x->end());
        }
        return out;
    }
    if (n.type == "Sqrt" || n.type == "Reciprocal") {
        auto x = from(0);
        if (!x) return x;
        for (auto & v : *x) {
            if (v) v = n.type == "Sqrt" ? std::sqrt(*v) : 1 / *v;
        }
        return x;
    }
    if (n.type == "Add" || n.type == "Sub" || n.type == "Mul" || n.type == "Div" || n.type == "Pow") {
        const auto a = from(0), b = from(1);
        if (!a || !b || a->empty() || b->empty() || (a->size() != b->size() && a->size() != 1 && b->size() != 1)) return std::nullopt;
        Numbers out(std::max(a->size(), b->size()));
        for (size_t i = 0; i < out.size(); ++i) {
            const auto &x = (*a)[a->size() == 1 ? 0 : i], &y = (*b)[b->size() == 1 ? 0 : i];
            if (x && y) out[i] = n.type == "Add" ? *x + *y : n.type == "Sub" ? *x - *y : n.type == "Mul" ? *x * *y : n.type == "Div" ? *x / *y : std::pow(*x, *y);
        }
        return out;
    }
    return std::nullopt;
}

std::optional<double> Scope::filled(const Operator & node) const {
    const Attribute * v = node.attribute("value");
    if (!v) return 0.0;
    const auto x = v->tensor ? read_numbers(in_, v->tensor->body, v->tensor->end) : std::nullopt;
    return x && x->size() == 1 ? (*x)[0] : std::nullopt;
}

std::optional<double> Scope::number(const std::string & name, int depth) const {
    const auto x = numbers(name, depth);
    return x && x->size() == 1 ? (*x)[0] : std::nullopt;
}

std::optional<Sizes> Scope::sizes(const std::string & name, int depth) const {
    if (const auto it = inputs.find(name); it != inputs.end()) return it->second.known ? std::optional<Sizes>(it->second.shape) : std::nullopt;
    if (const auto tensor = makers_.count(name) || constants_.count(name) ? constant(name) : std::nullopt) {
        Sizes dims;
        each(in_, tensor->body, tensor->end, [&](const Field & f) {
            if (f.number == 1) read_integers(in_, f, dims);
        });
        return dims;
    }
    const auto it = makers_.find(name);
    if (it == makers_.end()) return parent_ ? parent_->sizes(name, depth) : std::nullopt;
    if (depth > 24) return std::nullopt;
    const Operator & n    = nodes[it->second].op;
    const auto       from = [&](size_t i) { return i < n.inputs.size() ? sizes(n.inputs[i], depth + 1) : std::nullopt; };
    static const std::set<std::string> same{ "Cast", "Identity", "Neg", "Softmax", "Tanh", "SimplifiedLayerNormalization", "LayerNormalization", "RotaryEmbedding" };
    if (same.count(n.type)) return n.outputs[0] == name ? from(0) : std::nullopt;
    if (n.type == "Reshape") {
        const auto to = numbers(n.inputs.at(1), depth + 1);
        if (!to) return std::nullopt;
        Sizes out;
        for (const auto & d : *to) out.push_back(d && *d > 0 && *d == std::floor(*d) && *d < 1e15 ? static_cast<int64_t>(*d) : -1);
        return out;
    }
    if (n.type == "Unsqueeze") {
        auto              x    = from(0);
        const Attribute * old  = n.attribute("axes");
        const auto        axes = n.inputs.size() > 1 ? numbers(n.inputs[1], depth + 1) : old ? to_numbers(old->integers) : std::optional<Numbers>();
        if (!x || !axes || axes->size() != 1 || !(*axes)[0]) return std::nullopt;
        const double rank = static_cast<double>(x->size()) + 1, at = *(*axes)[0] < 0 ? *(*axes)[0] + rank : *(*axes)[0];
        if (at < 0 || at >= rank) return std::nullopt;
        x->insert(x->begin() + static_cast<ptrdiff_t>(at), 1);
        return x;
    }
    if (n.type == "Transpose") {
        const auto        x    = from(0);
        const Attribute * perm = n.attribute("perm");
        if (!perm || (x && x->size() != perm->integers.size())) return std::nullopt;
        Sizes out;
        for (const auto p : perm->integers) {
            if (p < 0 || p >= static_cast<int64_t>(perm->integers.size())) return std::nullopt;
            out.push_back(x ? (*x)[static_cast<size_t>(p)] : -1);
        }
        return out;
    }
    if (n.type == "Add" || n.type == "Mul" || n.type == "Sub" || n.type == "Div") {
        auto a = from(0), b = from(1);
        if (!a && !b) return std::nullopt;
        if (!a || !b) { // nothing has more than 4 dimensions here, and the sizes other than 1 are certain
            auto & known = a ? a : b;
            if (known->size() != 4) return std::nullopt;
            for (auto & d : *known) d = d == 1 ? -1 : d;
            return known;
        }
        if (a->size() < b->size()) std::swap(a, b);
        const size_t more = a->size() - b->size();
        for (size_t i = 0; i < b->size(); ++i) {
            int64_t & d = (*a)[more + i];
            if (d == 1 || (d < 0 && (*b)[i] > 1)) d = (*b)[i];
        }
        return a;
    }
    if (n.type == "Concat") {
        auto              x    = from(0);
        const Attribute * axis = n.attribute("axis");
        for (size_t i = 1; !x && i < n.inputs.size(); ++i) x = from(i);
        if (!x || !axis) return std::nullopt;
        const int64_t at = axis->integer < 0 ? axis->integer + static_cast<int64_t>(x->size()) : axis->integer;
        if (at < 0 || at >= static_cast<int64_t>(x->size())) return std::nullopt;
        int64_t sum = 0;
        for (size_t i = 0; sum >= 0 && i < n.inputs.size(); ++i) {
            const auto y = from(i);
            sum          = y && y->size() == x->size() && (*y)[static_cast<size_t>(at)] >= 0 ? sum + (*y)[static_cast<size_t>(at)] : -1;
        }
        (*x)[static_cast<size_t>(at)] = sum;
        return x;
    }
    if (n.type == "Slice" && n.inputs.size() >= 4) {
        auto       x = from(0);
        const auto one = [&](size_t i) { return n.inputs.size() > i ? number(n.inputs[i], depth + 1) : 1; };
        const auto start = one(1), end = one(2), axis = one(3), step = one(4);
        if (!x || !axis) return std::nullopt;
        const double at = *axis < 0 ? *axis + static_cast<double>(x->size()) : *axis;
        if (at < 0 || at >= static_cast<double>(x->size())) return std::nullopt;
        int64_t & d = (*x)[static_cast<size_t>(at)];
        if (d >= 0 && start && end && step == 1.0) {
            const double size = static_cast<double>(d);
            const auto   in   = [&](double v) { return std::clamp(v < 0 ? v + size : v, 0.0, size); };
            d                 = static_cast<int64_t>(std::max(0.0, in(*end) - in(*start)));
        } else {
            d = -1;
        }
        return x;
    }
    if (n.type == "Gather") { // one of the parts of a tensor, such as Q of QKV
        auto              x     = from(0);
        const auto        index = from(1);
        const Attribute * axis  = n.attribute("axis");
        const int64_t     at    = axis ? axis->integer : 0;
        if (!x || !index || !index->empty() || at < 0 || at >= static_cast<int64_t>(x->size())) return std::nullopt;
        x->erase(x->begin() + static_cast<ptrdiff_t>(at));
        return x;
    }
    return std::nullopt;
}

std::optional<std::vector<Dimension>> Scope::dimensions(const std::string & name, int depth) const {
    if (depth > 24) return std::nullopt;
    if (const auto it = makers_.find(name); it != makers_.end()) {
        const Operator & n = nodes[it->second].op;
        if (n.type == "Unsqueeze" || n.type == "Squeeze" || n.type == "Cast" || n.type == "Identity") return dimensions(n.inputs[0], depth + 1);
        if (n.type == "Concat") {
            std::vector<Dimension> out;
            for (const auto & i : n.inputs) {
                const auto part = dimensions(i, depth + 1);
                if (!part) return std::nullopt;
                out.insert(out.end(), part->begin(), part->end());
            }
            return out;
        }
        if (n.type == "Gather" && n.inputs.size() == 2) {
            const Operator * shape = maker(n.inputs[0], "Shape");
            const auto       axis  = numbers(n.inputs[1]);
            if (shape && shape->attributes.empty() && axis && axis->size() == 1 && (*axis)[0] && *(*axis)[0] >= 0) {
                return std::vector<Dimension>{ { shape->inputs[0], static_cast<int64_t>(*(*axis)[0]), std::nullopt } };
            }
        }
        if (n.type == "Shape") {
            const Attribute * start = n.attribute("start"), *end = n.attribute("end");
            const int64_t     first = start ? start->integer : 0;
            if (!end || first < 0 || end->integer < first || end->integer > 16) return std::nullopt;
            std::vector<Dimension> out;
            for (int64_t i = first; i < end->integer; ++i) out.push_back({ n.inputs[0], i, std::nullopt });
            return out;
        }
    } else if (parent_ && !constants_.count(name) && !inputs.count(name)) {
        return parent_->dimensions(name, depth);
    }
    const auto values = numbers(name);
    if (!values) return std::nullopt;
    std::vector<Dimension> out;
    for (const auto & v : *values) out.push_back({ "", 0, v });
    return out;
}

std::optional<Field> Scope::constant(const std::string & name) const {
    if (const auto it = constants_.find(name); it != constants_.end()) return it->second;
    if (const auto it = makers_.find(name); it != makers_.end()) {
        const Operator &  n = nodes[it->second].op;
        const Attribute * v = n.type == "Constant" ? n.attribute("value") : nullptr;
        return v ? v->tensor : std::nullopt;
    }
    return parent_ && !inputs.count(name) ? parent_->constant(name) : std::nullopt;
}

} // namespace transformers::onnx
