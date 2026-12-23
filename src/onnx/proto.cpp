#include "onnx/proto.h"

#include <algorithm>
#include <cstring>

namespace transformers::onnx {

namespace {

void put_attribute(std::string & node, const char * name, uint64_t type, const std::string & value) {
    std::string a;
    put_bytes(a, 1, name);
    a += value;
    put_varint(a, 20 << 3);
    put_varint(a, type);
    put_bytes(node, 5, a);
}

} // namespace

const Attribute * Operator::attribute(const std::string & name) const {
    const auto it = std::find_if(attributes.begin(), attributes.end(), [&](const Attribute & a) { return a.name == name; });
    return it == attributes.end() ? nullptr : &*it;
}

Operator read_operator(Reader & in, const Field & node) {
    Operator out;
    each(in, node.body, node.end, [&](const Field & f) {
        if (f.wire != 2) return;
        if (f.number == 1) out.inputs.push_back(text_of(in, f));
        if (f.number == 2) out.outputs.push_back(text_of(in, f));
        if (f.number == 4) out.type = text_of(in, f);
        if (f.number != 5) return;
        Attribute a;
        each(in, f.body, f.end, [&](const Field & v) {
            if (v.number == 1 && v.wire == 2) a.name = text_of(in, v);
            if (v.number == 3 && v.wire == 0) a.integer = static_cast<int64_t>(v.value);
            if (v.number == 5 && v.wire == 2) a.tensor = v;
            if (v.number == 6 && v.wire == 2) a.graph = v;
            if (v.number == 8) read_integers(in, v, a.integers);
        });
        out.attributes.push_back(std::move(a));
    });
    return out;
}

Info read_info(Reader & in, const Field & value_info) {
    Info       out;
    const auto inside = [&](const Field & f, uint32_t number, const auto & use) {
        each(in, f.body, f.end, [&](const Field & v) {
            if (v.number == number && v.wire == 2) use(v);
        });
    };
    inside(value_info, 1, [&](const Field & f) { out.name = text_of(in, f); });
    inside(value_info, 2, [&](const Field & type) {
        inside(type, 1, [&](const Field & tensor) {
            inside(tensor, 2, [&](const Field & dims) {
                out.known = true;
                inside(dims, 1, [&](const Field & dim) {
                    out.shape.push_back(-1);
                    out.dimensions.emplace_back();
                    each(in, dim.body, dim.end, [&](const Field & v) {
                        if (v.number == 1 && v.wire == 0) out.shape.back() = static_cast<int64_t>(v.value);
                        if (v.number == 2 && v.wire == 2) out.dimensions.back() = text_of(in, v);
                    });
                });
            });
        });
    });
    return out;
}

void graph_reads(Reader & in, const Field & graph, std::set<std::string> & out, int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    each(in, graph.body, graph.end, [&](const Field & f) {
        if (f.wire != 2) return;
        if (f.number == 12) out.insert(read_info(in, f).name);
        if (f.number != 1) return;
        const Operator n = read_operator(in, f);
        out.insert(n.inputs.begin(), n.inputs.end());
        for (const auto & a : n.attributes) {
            if (a.graph) graph_reads(in, *a.graph, out, depth + 1);
        }
    });
}

void put_integer(std::string & node, const char * name, int64_t value) {
    std::string v;
    put_varint(v, 3 << 3);
    put_varint(v, static_cast<uint64_t>(value));
    put_attribute(node, name, 2, v);
}

void put_float(std::string & node, const char * name, float value) {
    std::string v;
    uint32_t    bits;
    std::memcpy(&bits, &value, 4);
    put_varint(v, 2 << 3 | 5);
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<char>(bits >> (8 * i) & 255));
    put_attribute(node, name, 1, v);
}

void put_integers(std::string & node, const char * name, const std::vector<int64_t> & values) {
    std::string v;
    for (const auto i : values) {
        put_varint(v, 8 << 3);
        put_varint(v, static_cast<uint64_t>(i));
    }
    put_attribute(node, name, 7, v);
}

void put_string(std::string & node, const char * name, const std::string & value) {
    std::string v;
    put_bytes(v, 4, value);
    put_attribute(node, name, 3, v);
}

std::string int64_tensor(const std::string & name, const std::vector<int64_t> & values) {
    std::string tensor, bytes;
    put_varint(tensor, 1 << 3); // dims
    put_varint(tensor, values.size());
    put_varint(tensor, 2 << 3); // data_type: int64
    put_varint(tensor, 7);
    put_bytes(tensor, 8, name);
    for (const auto v : values) {
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<char>(static_cast<uint64_t>(v) >> (8 * i) & 255));
    }
    put_bytes(tensor, 9, bytes);
    return tensor;
}

std::string microsoft_operators() {
    std::string domain;
    put_bytes(domain, 1, "com.microsoft");
    put_varint(domain, 2 << 3);
    put_varint(domain, 1);
    return domain;
}

} // namespace transformers::onnx
