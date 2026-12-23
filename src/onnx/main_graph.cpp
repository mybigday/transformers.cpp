#include "onnx/main_graph.h"

namespace transformers::onnx {

MainGraph read_main_graph(Reader & in) {
    MainGraph graph;
    each(in, 0, in.size(), [&](const Field & message) {
        if (message.number != 7 || message.wire != 2) return;
        graph.body = message.body;
        graph.end  = message.end;
        each(in, message.body, message.end, [&](const Field & f) {
            if (f.wire != 2) return;
            if (f.number == 11) graph.inputs.insert(read_info(in, f).name);
            if (f.number == 12) graph.outputs.insert(read_info(in, f).name);
            if (f.number != 1) return;
            Node node;
            static_cast<Operator &>(node) = read_operator(in, f);
            node.start                    = f.start;
            for (const auto & a : node.attributes) {
                if (a.graph) graph_reads(in, *a.graph, graph.nested_uses, 1);
            }
            graph.nodes.push_back(std::move(node));
        });
    });
    return graph;
}

} // namespace transformers::onnx
