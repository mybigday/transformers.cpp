#include "onnx/rewrites/causal_mask.h"

#include <algorithm>

namespace transformers::onnx {

namespace {

constexpr double kLow = -1e4; // Softmax makes 0 of it

} // namespace

// Only of constants: Scope::numbers is made for shapes, and takes one side of Where.
std::optional<Numbers> CausalMask::numbers(const std::string & name) const {
    return scope_.constant(name) ? scope_.numbers(name) : std::nullopt;
}

bool CausalMask::is_number(const std::string & name, double value) const {
    const auto x = numbers(name);
    return x && x->size() == 1 && (*x)[0] == value;
}

// The length of the past, from any input that has a dimension with the same name.
bool CausalMask::is_past(const std::string & name) const {
    const auto   d    = scope_.dimensions(name);
    const Info * past = scope_.input(past_);
    if (!past || past->dimensions.size() != 4 || !d || d->size() != 1 || (*d)[0].tensor.empty() || (*d)[0].axis < 0) return false;
    if ((*d)[0].tensor == past_) return (*d)[0].axis == 2;
    const Info * other = scope_.input((*d)[0].tensor);
    const auto   axis  = static_cast<size_t>((*d)[0].axis);
    return other && axis < other->dimensions.size() && !past->dimensions[2].empty() && other->dimensions[axis] == past->dimensions[2];
}

// The tensors whose shapes, broadcast together, are the shape of a value
void CausalMask::shape_of(const std::string & name, std::set<std::string> & out, int depth) const {
    if (const auto s = scope_.sizes(name); s && s->empty()) return; // one number
    const Operator *                   n = scope_.maker(name);
    static const std::set<std::string> each{ "Add", "Sub", "Mul", "Equal", "Where", "Cast" };
    if (n && depth < 8 && each.count(n->type)) {
        for (const auto & i : n->inputs) shape_of(i, out, depth + 1);
        return;
    }
    if (n && depth < 8 && n->type == "Expand" && n->inputs.size() == 2) {
        const Operator * shape = scope_.maker(n->inputs[1], "Shape");
        if (shape && shape->attributes.empty()) {
            shape_of(n->inputs[0], out, depth + 1);
            return shape_of(shape->inputs[0], out, depth + 1);
        }
    }
    out.insert(name);
}

bool CausalMask::same_shape(const std::string & a, const std::string & b) const {
    std::set<std::string> x, y;
    shape_of(a, x);
    shape_of(b, y);
    return x == y;
}

// Whether each update goes to the row and the column that it has itself: indices[..., i, j, :] is [any, any, i, j].
bool CausalMask::scatters_in_place(const Operator & scatter, int depth) {
    const Operator *  parts = scope_.maker(scatter.inputs[1], "Concat");
    const Attribute * axis  = parts ? parts->attribute("axis") : nullptr;
    if (!axis || axis->integer != -1 || parts->inputs.size() != 4 || !scatter.attributes.empty()) return false;
    for (const Kind kind : { Kind::row, Kind::column }) {
        const Operator * one = scope_.maker(parts->inputs[kind == Kind::row ? 2 : 3], "Unsqueeze");
        if (!one || one->inputs.size() != 2 || !is_number(one->inputs[1], -1)) return false;
        const Fact f = fact(one->inputs[0], depth);
        if (f.kind != kind || f.after_past) return false;
    }
    return true;
}

CausalMask::Fact CausalMask::fact(const std::string & name, int depth) {
    if (depth > 40) return {};
    const auto [it, added] = facts_.try_emplace(name); // nothing until it is known, also for graphs with a circle
    if (added) it->second = find(name, depth + 1);
    return it->second;
}

CausalMask::Fact CausalMask::find(const std::string & name, int depth) {
    if (const auto x = numbers(name)) {
        const auto size = scope_.sizes(name);
        const bool low  = x->size() == 1 && (*x)[0] && *(*x)[0] <= kLow;
        return { low ? Kind::low : Kind::nothing, false, size ? static_cast<int>(size->size()) : -1 };
    }
    const Operator * made = scope_.maker(name);
    if (!made || made->outputs[0] != name) return {};
    const Operator &    n     = *made;
    const std::string & type  = n.type;
    const size_t        count = n.inputs.size();
    const auto          of    = [&](size_t i) { return fact(n.inputs[i], depth); };
    const auto          wider = [](const Fact & a, const Fact & b) { return a.rank < 0 || b.rank < 0 ? -1 : std::max(a.rank, b.rank); };

    if (type == "Range" && count == 3) {
        const bool zero = is_number(n.inputs[0], 0);
        return is_number(n.inputs[2], 1) && (zero || is_past(n.inputs[0])) ? Fact{ Kind::column, !zero, 1 } : Fact{};
    }
    if (type == "ConstantOfShape" && count == 1) {
        const auto x = scope_.filled(n);
        const auto s = scope_.numbers(n.inputs[0]);
        return x && *x <= kLow ? Fact{ Kind::low, false, s ? static_cast<int>(s->size()) : -1 } : Fact{};
    }
    if (type == "Trilu" && count == 2) { // the columns after those of the past are also after the diagonal
        const Attribute * upper = n.attribute("upper");
        const auto        from  = numbers(n.inputs[1]);
        return upper && upper->integer == 1 && from && from->size() == 1 && (*from)[0] && *(*from)[0] <= 1 && of(0).kind == Kind::low ? of(0) : Fact{};
    }
    if (type == "Greater" && count == 2) {
        const Fact a = of(0), b = of(1);
        return a.kind == Kind::column && !a.after_past && b.kind == Kind::row && b.after_past ? Fact{ Kind::later, false, wider(a, b) } : Fact{};
    }
    if (type == "Or" && count == 2) return of(0).kind == Kind::later || of(1).kind == Kind::later ? Fact{ Kind::later, false, wider(of(0), of(1)) } : Fact{};
    if (type == "Mul" && count == 2) {
        const Fact a = of(0), b = of(1);
        return (a.kind == Kind::low && b.kind == Kind::later) || (a.kind == Kind::later && b.kind == Kind::low) ? Fact{ Kind::low, false, wider(a, b) } : Fact{};
    }
    if (type == "Add" && count == 2) {
        for (const size_t i : { 0, 1 }) {
            const Fact x = of(i);
            if ((x.kind == Kind::row || x.kind == Kind::column) && !x.after_past && is_past(n.inputs[1 - i])) return { x.kind, true, x.rank };
        }
        return { Kind::nothing, false, wider(of(0), of(1)) };
    }
    if ((type == "Sub" || type == "LessOrEqual") && count == 2) return { Kind::nothing, false, wider(of(0), of(1)) };
    if (type == "Where" && count == 3) return of(1).kind == Kind::low && of(2).kind == Kind::low ? Fact{ Kind::low } : Fact{};
    if (type == "Cast") {
        const Attribute * to = n.attribute("to");
        const Fact        x  = of(0);
        const bool        ok = to && (to->integer == 1 || to->integer == 11 || (to->integer == 7 && x.kind != Kind::low)); // float, double, int64
        return ok ? x : Fact{};
    }
    if (type == "Transpose") {
        const Attribute * perm = n.attribute("perm");
        Fact              x    = of(0);
        if (x.rank != 2 || (x.kind != Kind::row && x.kind != Kind::column) || (perm && perm->integers != std::vector<int64_t>{ 1, 0 })) return {};
        x.kind = x.kind == Kind::row ? Kind::column : Kind::row;
        return x;
    }
    if (type == "Unsqueeze" && count == 2) { // only before the rows
        const auto axes = numbers(n.inputs[1]);
        Fact       x    = of(0);
        if (!axes || axes->empty()) return {};
        for (size_t i = 0; i < axes->size(); ++i) {
            const auto & a = (*axes)[i];
            if (!a || *a < 0 || (*a != static_cast<double>(i) && (x.rank < 0 || *a > x.rank + static_cast<double>(axes->size()) - 3))) return {};
        }
        if (x.rank >= 0) x.rank += static_cast<int>(axes->size());
        return x;
    }
    if (type == "Expand" && count == 2) {
        Fact       x = of(0);
        const auto s = scope_.numbers(n.inputs[1]);
        x.rank       = s && x.rank >= 0 ? std::max(x.rank, static_cast<int>(s->size())) : -1;
        return x;
    }
    if (type == "Slice" && count >= 4) { // the first ones of a dimension
        return is_number(n.inputs[1], 0) && numbers(n.inputs[3]) && (count == 4 || is_number(n.inputs[4], 1)) ? of(0) : Fact{};
    }
    if (type == "Reshape" && count == 2) {
        const Fact x = of(0);
        if (x.kind == Kind::column && x.rank == 1) { // one row for each
            const auto to = numbers(n.inputs[1]);
            return to && *to == Numbers{ -1.0, 1.0 } ? Fact{ Kind::row, x.after_past, 2 } : Fact{};
        }
        const Operator * shape = scope_.maker(n.inputs[1], "Shape");
        return shape && shape->attributes.empty() && same_shape(n.inputs[0], shape->inputs[0]) ? x : Fact{};
    }
    if (type == "ScatterND" && count == 3) {
        const Fact data = of(0);
        return data.kind == Kind::low && data.rank == 4 && of(2).kind == Kind::low && scatters_in_place(n, depth) ? data : Fact{};
    }
    return {};
}

} // namespace transformers::onnx
