#include "tflite/quantization.h"

#include "tflite/schema.h"

namespace transformers::tflite {

std::map<std::string, Quantization> quantizations(const Blob & blob) {
    const Buffer                        buffer = bytes_of(blob);
    const Table                         model  = Table::root(buffer);
    const Vector                        graphs = model.vector(kSubgraphs), signatures = model.vector(kSignatures);
    std::map<std::string, Quantization> out;
    const auto                          add = [&](const Table & graph, uint32_t index, const std::string & signature_name) {
        const Vector tensors = graph.vector(kTensors);
        if (index >= tensors.count) throw Error("invalid LiteRT model: there is no tensor " + std::to_string(index));
        const Table tensor = model.element(tensors, index);
        const auto  q      = tensor.table(kQuantization);
        if (!q) return;
        const Vector scales = q->vector(kScale), zeros = q->vector(kZeroPoint); // the zero points have 8 bytes
        if (scales.count != 1) return;
        const float scale = buffer.read<float>(scales.begin);
        if (!(scale > 0)) return;
        const Quantization found{ scale, zeros.count ? static_cast<float>(buffer.read<int64_t>(zeros.begin)) : 0 };
        out[tensor.string(kTensorName)] = found;
        if (!signature_name.empty()) out[signature_name] = found;
    };
    if (graphs.count) {
        const Table graph = model.element(graphs, 0);
        for (const uint32_t field : { kGraphInputs, kGraphOutputs }) {
            const Vector list = graph.vector(field);
            for (uint32_t i = 0; i < list.count; ++i) add(graph, buffer.read<uint32_t>(list.begin + 4 * uint64_t(i)), "");
        }
    }
    for (uint32_t s = 0; s < signatures.count; ++s) {
        const Table signature = model.element(signatures, s);
        const auto  index     = signature.get<uint32_t>(kSignatureGraph);
        if (index >= graphs.count) throw Error("invalid LiteRT model: a signature has no graph");
        for (const uint32_t field : { kSignatureInputs, kSignatureOutputs }) {
            const Vector list = signature.vector(field);
            for (uint32_t i = 0; i < list.count; ++i) {
                const Table one = model.element(list, i);
                add(model.element(graphs, index), one.get<uint32_t>(kMapTensor), one.string(kMapName));
            }
        }
    }
    return out;
}

} // namespace transformers::tflite
