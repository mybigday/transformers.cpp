#include "onnx/quantization.h"

#include "onnx/main_graph.h"

#include <cstring>
#include <functional>
#include <optional>
#include <utility>

namespace transformers::onnx {

namespace {

float float_of(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

// A tensor of one number, of a type that a scale or a zero point has. Nothing for others, and external ones.
std::optional<float> scalar(Reader & in, uint64_t pos, uint64_t end) {
    // The number is in the bytes of raw_data, or in float_data, or int32_data.
    const auto little = [&](const Field & f) {
        uint32_t bits = 0;
        for (uint64_t i = f.end; i-- > f.body;) bits = bits << 8 | in.byte(i);
        return bits;
    };
    uint64_t                type = 0;
    std::optional<uint32_t> bits;
    while (pos < end) {
        const Field f    = read_field(in, pos, end);
        const auto  size = f.end - f.body;
        pos              = f.end;
        if (f.number == 1) {
            for (uint64_t p = f.body; p < f.end;) { // packed or not
                if (read_varint(in, p, f.end) != 1) return std::nullopt;
            }
        }
        if (f.number == 2 && f.wire == 0) type = f.value;
        if (f.number == 14 && f.wire == 0 && f.value == 1) return std::nullopt;
        if ((f.number == 4 && size == 4) || (f.number == 9 && f.wire == 2 && size > 0 && size <= 4)) bits = little(f);
        if (f.number == 5 && size > 0) {
            uint64_t p = f.body;
            bits       = static_cast<uint32_t>(read_varint(in, p, f.end));
        }
    }
    if (!bits) return std::nullopt;
    switch (type) {
        case 1: return float_of(*bits);
        case 2: return static_cast<float>(static_cast<uint8_t>(*bits));
        case 3: return static_cast<float>(static_cast<int8_t>(*bits));
        case 4: return static_cast<float>(static_cast<uint16_t>(*bits));
        case 5: return static_cast<float>(static_cast<int16_t>(*bits));
        default: return std::nullopt;
    }
}

} // namespace

std::map<std::string, Quantization> quantizations(const Blob & model) {
    Reader                                                          in(model);
    const MainGraph                                                     graph = read_main_graph(in);
    std::map<std::string, std::pair<std::string, std::string>>      names; // of the scale and the zero point
    std::map<std::string, std::optional<float>>                     numbers;
    for (const auto & node : graph.nodes) {
        const bool from = node.type == "DequantizeLinear", to = node.type == "QuantizeLinear";
        if (!(from || to) || node.inputs.size() < 2 || node.outputs.empty()) continue;
        const std::string & value = from ? node.inputs[0] : node.outputs[0];
        if (!(from ? graph.inputs : graph.outputs).count(value) || names.count(value)) continue;
        const std::string zero = node.inputs.size() > 2 ? node.inputs[2] : std::string();
        names[value]           = { node.inputs[1], zero };
        numbers[node.inputs[1]];
        numbers[zero];
    }
    std::map<std::string, Quantization> out;
    if (names.empty()) return out;

    for (uint64_t pos = graph.body; pos < graph.end;) {
        const Field f = read_field(in, pos, graph.end);
        pos           = f.end;
        if (f.wire != 2 || (f.number != 1 && f.number != 5)) continue;
        std::string name, type;
        Field       tensor = f;
        for (uint64_t p = f.body; p < f.end;) { // the name of an initializer, or what a Constant makes
            const Field a = read_field(in, p, f.end);
            p             = a.end;
            if (a.wire != 2) continue;
            if (f.number == 5 && a.number == 8) name = in.string(a.body, a.end - a.body);
            if (f.number == 1 && a.number == 2) name = in.string(a.body, a.end - a.body);
            if (f.number == 1 && a.number == 4) type = in.string(a.body, a.end - a.body);
            if (f.number != 1 || a.number != 5) continue;
            for (uint64_t q = a.body; q < a.end;) {
                const Field v = read_field(in, q, a.end);
                q             = v.end;
                if (v.number == 5 && v.wire == 2) tensor = v;
            }
        }
        const auto wanted = numbers.find(name);
        if (name.empty() || wanted == numbers.end() || (f.number == 1 && (type != "Constant" || tensor.start == f.start))) continue;
        wanted->second = scalar(in, tensor.body, tensor.end);
    }
    for (const auto & [value, which] : names) {
        const auto scale = numbers[which.first], zero = which.second.empty() ? std::optional<float>(0.0f) : numbers[which.second];
        if (scale && zero && *scale > 0) out[value] = { *scale, *zero };
    }
    return out;
}

bool rounds_by_range(const Blob & model) {
    Reader                                          in(model);
    const std::function<bool(const Field &, int)> find = [&](const Field & graph, int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        bool found = false;
        each(in, graph.body, graph.end, [&](const Field & f) {
            if (found || f.number != 1 || f.wire != 2) return;
            const Operator node = read_operator(in, f);
            found               = node.type.rfind("DynamicQuantize", 0) == 0;
            for (const auto & a : node.attributes) found = found || (a.graph && find(*a.graph, depth + 1));
        });
        return found;
    };
    bool found = false;
    each(in, 0, in.size(), [&](const Field & f) { found = found || (f.number == 7 && f.wire == 2 && find(f, 0)); });
    return found;
}

} // namespace transformers::onnx
