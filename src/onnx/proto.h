#pragma once

#include "utils/protobuf.h"

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

// Reads and writes the messages of onnx.proto: nodes, attributes, tensors, and the shapes of inputs.
namespace transformers::onnx {

using namespace protobuf;

[[noreturn]] inline void fail(const std::string & why) {
    throw Error("invalid ONNX model: " + why);
}

constexpr int kMaxDepth = 200; // of nested messages

class Reader : public protobuf::Reader {
public:
    explicit Reader(const Blob & blob) : protobuf::Reader(blob, "ONNX model") {}
};

struct Attribute {
    std::string          name;
    int64_t              integer = 0;
    std::vector<int64_t> integers;
    std::optional<Field> graph, tensor;
};

struct Operator {
    std::string              type;
    std::vector<std::string> inputs, outputs;
    std::vector<Attribute>   attributes;

    const Attribute * attribute(const std::string & name) const;
};

Operator read_operator(Reader & in, const Field & node);

// Adds the names of all that a graph and those inside of it read, and return.
void graph_reads(Reader & in, const Field & graph, std::set<std::string> & out, int depth = 0);

// The sizes of a tensor or of an input, with -1 for those that are not known, and the names of dimensions that have one
struct Info {
    std::string              name;
    std::vector<int64_t>     shape;
    std::vector<std::string> dimensions;
    bool                     known = false; // whether there is a shape
};

Info read_info(Reader & in, const Field & value_info);

// Attributes, as fields of a node
void put_integer(std::string & node, const char * name, int64_t value);
void put_float(std::string & node, const char * name, float value);
void put_integers(std::string & node, const char * name, const std::vector<int64_t> & values);
void put_string(std::string & node, const char * name, const std::string & value);

// A list of int64 as a tensor, for the initializers of a graph.
std::string int64_tensor(const std::string & name, const std::vector<int64_t> & values);

// The import of the operators of Microsoft, for models that have none of them yet
std::string microsoft_operators();

} // namespace transformers::onnx
