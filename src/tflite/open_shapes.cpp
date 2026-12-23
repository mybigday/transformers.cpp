#include "tflite/open_shapes.h"

#include "tflite/schema.h"

#include <cstring>

namespace transformers::tflite {

void close_shapes(std::string & bytes) {
    const Buffer buffer(bytes.data(), bytes.size()); // only numbers in it change
    const Table  model  = Table::root(buffer);
    const Vector graphs = model.vector(kSubgraphs);
    for (uint32_t g = 0; g < graphs.count; ++g) {
        const Table  graph   = model.element(graphs, g);
        const Vector tensors = graph.vector(kTensors);
        for (uint32_t t = 0; t < tensors.count; ++t) {
            const Table  tensor = model.element(tensors, t);
            const Vector shape = tensor.vector(kShape), open = tensor.vector(kOpenShape);
            for (uint32_t d = 0; d < open.count && open.count == shape.count; ++d) {
                const uint64_t at = open.begin + 4 * uint64_t(d);
                if (buffer.read<int32_t>(at) >= 0) continue;
                const auto size = buffer.read<int32_t>(shape.begin + 4 * uint64_t(d));
                std::memcpy(&bytes[static_cast<size_t>(at)], &size, sizeof(size));
            }
        }
    }
}

} // namespace transformers::tflite
