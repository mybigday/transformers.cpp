#include "onnx/device_graphs.h"

#include "onnx/proto.h"

namespace transformers::onnx {

namespace {

// A tensor of any shape, or a list
std::string value(const char * name, DType dtype, bool list = false) {
    std::string tensor, type, info;
    put_varint(tensor, 1 << 3); // elem_type
    put_varint(tensor, static_cast<uint64_t>(dtype));
    if (list) {
        std::string dimension, shape;
        put_bytes(dimension, 2, "count");
        put_bytes(shape, 1, dimension);
        put_bytes(tensor, 2, shape);
    }
    put_bytes(type, 1, tensor);
    put_bytes(info, 1, name);
    put_bytes(info, 2, type);
    return info;
}

std::string model(const std::string & node, const std::vector<std::string> & inputs, const std::string & output) {
    std::string graph, operators, out;
    put_bytes(graph, 1, node);
    put_bytes(graph, 2, "device");
    for (const auto & in : inputs) put_bytes(graph, 11, in);
    put_bytes(graph, 12, output);
    put_bytes(operators, 1, "");
    put_varint(operators, 2 << 3);
    put_varint(operators, 17);
    put_varint(out, 1 << 3); // ir_version
    put_varint(out, 8);
    put_bytes(out, 7, graph);
    put_bytes(out, 8, operators);
    return out;
}

} // namespace

std::string copy_graph(DType dtype) {
    std::string node;
    put_bytes(node, 1, "x");
    put_bytes(node, 2, "y");
    put_bytes(node, 4, "Identity");
    return model(node, { value("x", dtype) }, value("y", dtype));
}

std::string gather_graph(DType dtype, size_t axis) {
    std::string node;
    put_bytes(node, 1, "x");
    put_bytes(node, 1, "places");
    put_bytes(node, 2, "y");
    put_bytes(node, 4, "Gather");
    put_integer(node, "axis", static_cast<int64_t>(axis));
    return model(node, { value("x", dtype), value("places", DType::i32, true) }, value("y", dtype));
}

} // namespace transformers::onnx
