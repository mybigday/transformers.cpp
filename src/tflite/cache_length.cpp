#include "tflite/cache_length.h"

#include "tflite/schema.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <string_view>

namespace transformers::tflite {

bool free_length(std::string & bytes, int64_t length) {
    const Buffer buffer(bytes.data(), bytes.size());
    const Table  model   = Table::root(buffer);
    const Vector codes   = model.vector(kOperatorCodes), graphs = model.vector(kSubgraphs), all = model.vector(kModelBuffers);
    const auto   integer = [&](const Vector & v, uint32_t i) { return buffer.read<int32_t>(v.begin + 4 * uint64_t(i)); };

    // The data of a tensor: where it is, and how many bytes; none for one that is not a constant.
    const auto data_of = [&](const Table & tensor) -> Vector {
        const auto index = tensor.get<uint32_t>(kTensorBuffer);
        if (index >= all.count) throw Error("invalid LiteRT model: a tensor has no buffer");
        const Table    data = model.element(all, index);
        const uint64_t at   = data.find(kData), offset = data.get<uint64_t>(kDataOffset), size = data.get<uint64_t>(kDataSize);
        if (offset > 1) return offset + size <= bytes.size() && size <= UINT32_MAX ? Vector{ offset, static_cast<uint32_t>(size) } : Vector{};
        if (!at) return {};
        const uint64_t begin = buffer.follow(at);
        return { begin + 4, buffer.read<uint32_t>(begin) };
    };

    // Whether options that only the operator can read have the length in them. They are FlexBuffers or unknown, so any place counts.
    const auto has_length = [&](const Table & table, uint32_t field) {
        const uint64_t at = table.find(field);
        if (!at) return false;
        const uint64_t begin = buffer.follow(at), count = buffer.read<uint32_t>(begin);
        if (count) buffer.read<uint8_t>(begin + 3 + count);
        const std::string_view options(bytes.data() + begin + 4, static_cast<size_t>(count));
        const auto             has = [&](auto value) { return options.find(std::string_view(reinterpret_cast<const char *>(&value), sizeof(value))) != std::string_view::npos; };
        const bool             small = length <= UINT16_MAX;
        return (small ? has(static_cast<uint16_t>(length)) : has(static_cast<uint32_t>(length))) || has(static_cast<float>(length)) || has(static_cast<double>(length));
    };

    std::set<uint64_t> places; // of the length in a shape
    std::set<uint64_t> shapes, others; // constants with the length, by what they are for
    for (uint32_t g = 0; g < graphs.count; ++g) {
        const Table        graph     = model.element(graphs, g);
        const Vector       tensors   = graph.vector(kTensors), operators = graph.vector(kOperators);
        std::set<uint64_t> of_length; // tensors
        for (uint32_t t = 0; t < tensors.count; ++t) {
            const Table  tensor = model.element(tensors, t);
            const Vector data = data_of(tensor), shape = tensor.vector(kShape);
            if (!data.count && !tensor.get<uint32_t>(kExternal)) continue; // not a constant
            for (uint32_t d = 0; d < shape.count; ++d) {
                if (integer(shape, d) == length) return false; // a value for each token
            }
            const auto type = tensor.get<int8_t>(kType);
            const int  size = type == kInt32 ? 4 : type == kInt64 ? 8 : 0;
            for (uint32_t i = 0; type == kFloat32 && i < data.count / 4; ++i) {
                if (std::abs(std::abs(buffer.read<float>(data.begin + 4 * uint64_t(i))) - static_cast<float>(length)) <= 1) return false;
            }
            int with = 0, free = 0;
            for (uint32_t i = 0; size && i < data.count / static_cast<uint32_t>(size); ++i) {
                const uint64_t at    = data.begin + uint64_t(i) * static_cast<uint64_t>(size);
                const int64_t  value = size == 4 ? buffer.read<int32_t>(at) : buffer.read<int64_t>(at);
                free += value == -1;
                if (value == length) {
                    ++with;
                    if (size == 4) places.insert(at);
                } else if (value && (value % length == 0 || value == length - 1 || value == length + 1)) {
                    return false;
                }
            }
            if (!with) continue;
            if (with > 1 || free || size != 4) return false;
            of_length.insert(t);
            others.insert(data.begin);
        }
        for (uint32_t o = 0; o < operators.count; ++o) {
            const Table  op     = model.element(operators, o);
            const Vector inputs = op.vector(kInputs);
            const auto   index  = op.get<uint32_t>(kOpcode);
            if (has_length(op, kCustom)) return false;
            const auto more = op.table(kMore);
            // This one only says how long the cache is. The CPU runs the graph that it stands for, which is checked like the others.
            const bool known = more && op.get<uint8_t>(kKind2) == kComposite && more->string(0) == "odml.cache_update";
            if (more && op.get<uint8_t>(kKind2) == kComposite && !known && has_length(*more, kAttributes)) return false;
            if (index >= codes.count) throw Error("invalid LiteRT model: an operator has no code");
            const Table code    = model.element(codes, index);
            const bool  reshape = std::max<int32_t>(code.get<int8_t>(kOldCode), code.get<int32_t>(kCode)) == kReshape;
            for (uint32_t i = 0; i < inputs.count; ++i) {
                const int32_t t = integer(inputs, i);
                if (t < 0 || !of_length.count(static_cast<uint64_t>(t))) continue;
                if (!reshape || i != 1) return false;
                shapes.insert(data_of(model.element(tensors, static_cast<uint32_t>(t))).begin);
            }
        }
    }
    if (shapes != others) return false; // one is used in a way that is not known
    const int32_t rest = -1;
    for (const uint64_t at : places) bytes.replace(static_cast<size_t>(at), 4, reinterpret_cast<const char *>(&rest), 4);
    return true;
}

} // namespace transformers::tflite
