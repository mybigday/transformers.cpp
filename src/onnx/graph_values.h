#pragma once

#include "onnx/proto.h"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

// What the nodes of a graph say about its values without running it: who makes and reads them, their shapes, and small numbers.
namespace transformers::onnx {

using Numbers = std::vector<std::optional<double>>;
using Sizes   = std::vector<int64_t>; // -1: not known

Numbers to_numbers(const std::vector<int64_t> & integers);

struct GraphNode {
    Operator    op;
    std::string bytes; // of its message
};

// One of the dimensions of `tensor`, or a number, in a list that makes a shape. Without both, it is something else.
struct Dimension {
    std::string           tensor;
    int64_t               axis = 0;
    std::optional<double> number;
};

// What is known about the values of a graph, and of the graphs around it
class Scope {
public:
    Scope(Reader & in, const Field & message, const Scope * parent);

    const Operator * maker(const std::string & name) const;
    const Operator * maker(const std::string & name, const char * type) const;

    // The only node that reads a value; null when there are more, or when it leaves the graph.
    std::optional<size_t> reader(const std::string & name) const;

    const Info * input(const std::string & name) const;

    // The numbers in a tensor, as a list. Nothing when not even their count is known.
    std::optional<Numbers> numbers(const std::string & name, int depth = 0) const;

    std::optional<double> number(const std::string & name, int depth = 0) const;

    // What a node ConstantOfShape repeats
    std::optional<double> filled(const Operator & node) const;

    // The shape of a tensor. Nothing when the number of its dimensions is not known.
    std::optional<Sizes> sizes(const std::string & name, int depth = 0) const;

    // Where the numbers in a shape are from. Nothing when their count is not known.
    std::optional<std::vector<Dimension>> dimensions(const std::string & name, int depth = 0) const;

    // The TensorProto of an initializer, or of a node Constant
    std::optional<Field> constant(const std::string & name) const;

    Reader & in() const { return in_; }

    std::vector<GraphNode>      nodes;
    std::map<std::string, Info> inputs;
    std::set<std::string>       outputs;

private:
    Reader &                                   in_;
    const Scope *                              parent_;
    std::map<std::string, Field>               constants_;
    std::map<std::string, size_t>              makers_;
    std::map<std::string, std::vector<size_t>> readers_;
};

} // namespace transformers::onnx
