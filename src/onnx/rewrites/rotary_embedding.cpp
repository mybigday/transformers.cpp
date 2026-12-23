#include "onnx/rewrites/rotary_embedding.h"

#include "onnx/external_data.h"

#include <algorithm>
#include <cstring>

namespace transformers::onnx {

std::optional<Rotation> RotationMatcher::match(const std::string & name) {
    // With the part that is not turned, when there is one
    const Operator *     sum = scope_.maker(name);
    std::optional<Range> rest;
    if (sum && sum->type == "Concat") {
        const Attribute * axis = sum->attribute("axis");
        if (!axis || (axis->integer != -1 && axis->integer != 3) || sum->inputs.size() != 2) return std::nullopt;
        rest = range(sum->inputs[1]);
        if (!rest) return std::nullopt;
        sum = scope_.maker(sum->inputs[0]);
    }
    if (!sum || sum->type != "Add") return std::nullopt;

    // Which of the products is the one with the turned halves, and which of its factors
    for (size_t order = 0; order < 8; ++order) {
        const Operator * plain = scope_.maker(sum->inputs[order & 1], "Mul"), *turned = scope_.maker(sum->inputs[1 - (order & 1)], "Mul");
        if (!plain || !turned) return std::nullopt;
        const std::string &x = plain->inputs[order >> 1 & 1], &cos = plain->inputs[1 - (order >> 1 & 1)];
        const std::string &half = turned->inputs[order >> 2], &sin = turned->inputs[1 - (order >> 2)];

        const Operator *  joined = scope_.maker(half, "Concat");
        const Attribute * axis   = joined ? joined->attribute("axis") : nullptr;
        if (!axis || (axis->integer != -1 && axis->integer != 3) || joined->inputs.size() != 2) continue;
        const Operator * minus = scope_.maker(joined->inputs[0], "Neg");
        if (!minus) continue;
        const auto second = range(minus->inputs[0]), first = range(joined->inputs[1]);
        if (!first || !second || first->tensor != x || second->tensor != x) return std::nullopt;
        if (first->begin != 0 || first->end * 2 != first->size || second->begin != first->end || second->end != first->size) return std::nullopt;

        Rotation out;
        out.x       = x;
        out.rotated = first->size;
        if (rest) {
            const auto start = range(x);
            if (!start || start->tensor != rest->tensor || start->begin != 0 || start->end != out.rotated || rest->begin != out.rotated || rest->end != rest->size) return std::nullopt;
            out.x    = start->tensor;
            out.part = true;
        }
        if (!same_for_heads(cos) || !same_for_heads(sin)) return std::nullopt;
        const auto c_made = mirrored(cos), s_made = mirrored(sin);
        if (!c_made || !s_made || c_made->alike != s_made->alike) return std::nullopt;
        out.made = c_made->how + "|" + s_made->how + "|" + std::to_string(out.rotated);
        out.cos = without_unsqueeze(cos);
        out.sin = without_unsqueeze(sin);
        const Operator *c = scope_.maker(out.cos, "Gather"), *s = scope_.maker(out.sin, "Gather");
        if (c && s) { // `mirrored` found that they have the same rows
            out.rows = c->inputs[1];
            out.cos  = uncut(c->inputs[0]);
            out.sin  = uncut(s->inputs[0]);
            if (!scope_.constant(out.cos) || !scope_.constant(out.sin)) out.cos = without_unsqueeze(cos), out.sin = without_unsqueeze(sin), out.rows.clear();
        }
        return out;
    }
    return std::nullopt;
}

std::optional<RotationMatcher::Range> RotationMatcher::range(const std::string & name) const {
    const Operator * n = scope_.maker(name);
    if (!n) return std::nullopt;
    Range out;
    if (n->type == "Slice" && n->inputs.size() >= 4) {
        const auto start = scope_.number(n->inputs[1]), end = scope_.number(n->inputs[2]), axis = scope_.number(n->inputs[3]);
        const auto step = n->inputs.size() > 4 ? scope_.number(n->inputs[4]) : 1;
        const auto size = scope_.sizes(n->inputs[0]);
        if (!start || !end || step != 1.0 || (axis != -1.0 && axis != 3.0) || !size || size->size() != 4 || size->back() <= 0) return std::nullopt;
        const double all = static_cast<double>(size->back());
        const auto   at  = [&](double v) { return static_cast<int64_t>(std::clamp(v < 0 ? v + all : v, 0.0, all)); };
        out              = { n->inputs[0], at(*start), at(*end), size->back() };
    } else if (n->type == "Split") {
        const Attribute * axis = n->attribute("axis"), *old = n->attribute("split");
        const auto        size = scope_.sizes(n->inputs[0]);
        if (!axis || (axis->integer != -1 && axis->integer != 3) || !size || size->size() != 4 || size->back() <= 0) return std::nullopt;
        Numbers parts(n->outputs.size());
        if (old) {
            parts = to_numbers(old->integers);
        } else if (n->inputs.size() > 1 && !n->inputs[1].empty()) {
            const auto given = scope_.numbers(n->inputs[1]);
            if (!given) return std::nullopt;
            parts = *given;
        } else if (size->back() % static_cast<int64_t>(parts.size()) == 0) {
            for (auto & p : parts) p = static_cast<double>(size->back() / static_cast<int64_t>(parts.size()));
        }
        if (parts.size() != n->outputs.size()) return std::nullopt;
        out = { n->inputs[0], 0, 0, size->back() };
        for (size_t i = 0; i < parts.size(); ++i) {
            if (!parts[i] || *parts[i] < 0 || *parts[i] > static_cast<double>(out.size)) return std::nullopt;
            out.begin = out.end;
            out.end += static_cast<int64_t>(*parts[i]);
            if (n->outputs[i] == name) return out;
        }
        return std::nullopt;
    } else {
        return std::nullopt;
    }
    return out;
}

// Whether its dimension for the heads is 1. It is multiplied with [batch, heads, length, size], for any length, so after
// Unsqueeze(1) it can only be [batch, 1, length, size].
bool RotationMatcher::same_for_heads(const std::string & name) const {
    if (const auto size = scope_.sizes(name); size && size->size() == 4) return (*size)[1] == 1;
    std::string at = name;
    for (int i = 0; i < 8; ++i) {
        const Operator * n = scope_.maker(at);
        if (!n) return false;
        if (n->type == "Unsqueeze") {
            const auto        axis = n->inputs.size() > 1 ? scope_.numbers(n->inputs[1]) : std::nullopt;
            const Attribute * old  = n->attribute("axes");
            if (axis) return std::any_of(axis->begin(), axis->end(), [](const auto & v) { return v == 1.0; });
            return old && std::count(old->integers.begin(), old->integers.end(), 1) > 0;
        }
        if (n->type != "Cast" && n->type != "Identity" && !((n->type == "Mul" || n->type == "Div") && scope_.number(n->inputs[1]))) return false;
        at = n->inputs[0];
    }
    return false;
}

std::string RotationMatcher::without_unsqueeze(std::string name) const {
    for (int i = 0; i < 8; ++i) {
        const Operator * n = scope_.maker(name, "Unsqueeze");
        if (!n) break;
        name = n->inputs[0];
    }
    return name;
}

std::string RotationMatcher::uncut(const std::string & rows) {
    std::string            name = rows;
    std::optional<int64_t> type;
    for (int i = 0; i < 4; ++i) {
        const Operator * n = scope_.maker(name);
        if (!n) break;
        if (n->type == "Cast") {
            const Attribute * to = n->attribute("to");
            if (!to || (type && *type != to->integer)) return rows;
            type = to->integer;
        } else if (n->type != "Slice" || n->inputs.size() < 4 || scope_.number(n->inputs[1]) != 0.0 || scope_.number(n->inputs[3]) != 0.0 || (n->inputs.size() > 4 && scope_.number(n->inputs[4]) != 1.0)) {
            break;
        }
        name = n->inputs[0];
    }
    if (!type) return name;
    return scope_.constant(name) && table(name).type == *type ? name : rows;
}

std::optional<RotationMatcher::Mirrored> RotationMatcher::mirrored(const std::string & name, int depth) {
    if (depth > 24) return std::nullopt;
    if (scope_.constant(name)) {
        const Table & t = table(name);
        return t.equal_halves ? std::optional<Mirrored>({ name, "table of " + std::to_string(t.rows) }) : std::nullopt;
    }
    const Operator * n = scope_.maker(name);
    if (!n) return std::nullopt;
    const auto from = [&](const std::string & input, const std::string & how, const std::string & alike) {
        auto out = mirrored(input, depth + 1);
        if (out) out->how = how + " " + out->how, out->alike = alike + " " + out->alike;
        return out;
    };
    if (n->type == "Cos" || n->type == "Sin") return from(n->inputs[0], n->type, "wave");
    if (n->type == "Identity") return from(n->inputs[0], n->type, n->type);
    if (n->type == "Unsqueeze") return from(n->inputs[0], n->type, n->type); // the last dimension stays the last: rows are [length, size]
    if (n->type == "Cast") {
        const Attribute * to = n->attribute("to");
        return to ? from(n->inputs[0], "Cast " + std::to_string(to->integer), n->type) : std::nullopt;
    }
    if (n->type == "Mul" || n->type == "Div") {
        if (const auto by = scope_.number(n->inputs[1])) return from(n->inputs[0], n->type + " " + std::to_string(*by), "scaled");
        const auto by = n->type == "Mul" ? scope_.number(n->inputs[0]) : std::nullopt;
        return by ? from(n->inputs[1], n->type + " " + std::to_string(*by), "scaled") : std::nullopt;
    }
    if (n->type == "Gather" && n->inputs.size() == 2) { // rows of a table
        const Attribute * axis = n->attribute("axis");
        const std::string how  = "rows " + n->inputs[1];
        return axis && axis->integer != 0 ? std::nullopt : from(uncut(n->inputs[0]), how, how);
    }
    if (n->type == "Slice" && n->inputs.size() >= 4) {
        const std::string how = "from " + n->inputs[1] + " to " + n->inputs[2] + (n->inputs.size() > 4 ? " by " + n->inputs[4] : "");
        return scope_.number(n->inputs[3]) == 0.0 ? from(n->inputs[0], how, how) : std::nullopt;
    }
    if (n->type == "Concat") {
        const Attribute * axis = n->attribute("axis");
        if (!axis || axis->integer != -1) return std::nullopt;
        if (n->inputs.size() == 2 && n->inputs[0] == n->inputs[1]) return Mirrored{ "twice " + n->inputs[0], "twice " + n->inputs[0] }; // torch.cat((freqs, freqs), dim=-1)
        return mirrored_sections(*n, depth);
    }
    return std::nullopt;
}

// For positions in time, height and width, as in Qwen2-VL: angles [3, batch, length, size] are cut into the same sections in both
// halves, and the section number i of each half is for the same one of the three.
std::optional<RotationMatcher::Mirrored> RotationMatcher::mirrored_sections(const Operator & concat, int depth) {
    const size_t count = concat.inputs.size(), half = count / 2;
    if (count % 2 || count < 2) return std::nullopt;
    const Operator *      split = nullptr;
    std::vector<double>   which;
    std::string           how = "sections";
    for (size_t i = 0; i < count; ++i) {
        const Operator * one = scope_.maker(concat.inputs[i], "Gather");
        const Operator * all = one && one->inputs.size() == 2 ? scope_.maker(one->inputs[0], "Split") : nullptr;
        const Attribute * axis = one ? one->attribute("axis") : nullptr;
        const auto       at  = all ? scope_.number(one->inputs[1]) : std::nullopt;
        if (!at || (axis && axis->integer != 0) || (split && split != all) || all->outputs.size() != count || all->outputs[i] != one->inputs[0]) return std::nullopt;
        split = all;
        which.push_back(*at);
        how += " " + std::to_string(*at);
    }
    const Attribute * axis = split->attribute("axis"), *old = split->attribute("split");
    if (!axis || axis->integer != -1) return std::nullopt;
    const auto sizes = old ? to_numbers(old->integers) : split->inputs.size() > 1 ? scope_.numbers(split->inputs[1]) : std::nullopt;
    if (!sizes || sizes->size() != count) return std::nullopt;
    for (size_t i = 0; i < count; ++i) {
        const auto &a = (*sizes)[i % half], &b = (*sizes)[i % half + half];
        if (!a || a != b || which[i % half] != which[i % half + half]) return std::nullopt;
        how += " " + std::to_string(*a);
    }
    auto out = mirrored(split->inputs[0], depth + 1);
    if (out) out->how = how + " " + out->how, out->alike = how + " " + out->alike;
    return out;
}

const RotationMatcher::Table & RotationMatcher::table(const std::string & name) {
    const auto [seen, added] = tables_.try_emplace(name);
    Table & out              = seen->second;
    if (!added) return out;
    constexpr int64_t    kMost = int64_t{ 1 } << 26; // bytes
    const Field          f     = *scope_.constant(name);
    Reader &             in    = scope_.in();
    std::vector<int64_t> dims;
    std::string          data;
    bool                 inside = false;
    each(in, f.body, f.end, [&](const Field & v) {
        if (v.number == 1) read_integers(in, v, dims);
        if (v.number == 2 && v.wire == 0) out.type = static_cast<int64_t>(v.value);
        if (v.number == 9 && v.wire == 2 && v.end - v.body <= static_cast<uint64_t>(kMost)) data = text_of(in, v), inside = true;
    });
    const int64_t bytes = out.type == 1 ? 4 : out.type == 10 ? 2 : 0; // float, float16
    if (!bytes || dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0 || dims[1] % 2 || dims[0] > kMost || dims[1] > kMost / bytes / dims[0]) return out;
    out.rows        = dims[0];
    const auto size = static_cast<uint64_t>(dims[0] * dims[1] * bytes);
    if (!inside) {
        const auto place = external_place(in, f);
        if (!place || !read_ || (place->length && *place->length != size)) return out;
        read_(place->location, place->offset, size, data);
    }
    if (data.size() != size) return out;
    const auto half = static_cast<size_t>(dims[1] * bytes / 2);
    for (size_t at = 0; at < data.size(); at += 2 * half) {
        if (std::memcmp(data.data() + at, data.data() + at + half, half) != 0) return out;
    }
    out.equal_halves = true;
    return out;
}

} // namespace transformers::onnx
