#pragma once

#include "onnx/proto.h"

#include <set>
#include <string>
#include <vector>

namespace transformers::onnx {

struct Node : Operator {
    uint64_t start = 0; // of its field in the graph
};

// The graph of a model that is not inside of another one: its nodes, and the names of values.
struct MainGraph {
    uint64_t              body = 0, end = 0; // where it is in the file
    std::vector<Node>     nodes;
    std::set<std::string> inputs, outputs;
    std::set<std::string> nested_uses; // values that subgraphs use; some are from the main graph
};

MainGraph read_main_graph(Reader & in);

} // namespace transformers::onnx
