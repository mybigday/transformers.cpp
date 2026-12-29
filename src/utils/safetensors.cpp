#include "utils/safetensors.h"

#include "nlohmann/json.hpp"
#include "transformers/error.h"

#include <iterator>
#include <utility>

namespace transformers::safetensors {

namespace {

using nlohmann::json;

constexpr uint64_t kMaxHeader = 100'000'000; // as the library of the format has it

constexpr std::pair<DType, const char *> kTypes[] = {
    { DType::f16, "F16" }, { DType::bf16, "BF16" }, { DType::f32, "F32" }, { DType::f64, "F64" }, { DType::i8, "I8" }, { DType::u8, "U8" }, { DType::i16, "I16" },
    { DType::u16, "U16" }, { DType::i32, "I32" }, { DType::u32, "U32" }, { DType::i64, "I64" }, { DType::u64, "U64" }, { DType::boolean, "BOOL" },
};

} // namespace

const char * name_of(DType dtype) {
    for (const auto & [type, name] : kTypes) {
        if (type == dtype) return name;
    }
    throw Error(std::string("a tensor of type ") + dtype_name(dtype) + " cannot be saved");
}

std::string header(const std::map<std::string, std::string> & metadata, const std::vector<Entry> & entries) {
    json     out{ { "__metadata__", metadata } };
    uint64_t end = 0;
    for (const auto & entry : entries) {
        const uint64_t begin = end;
        end += static_cast<uint64_t>(element_count(entry.shape)) * dtype_size(entry.dtype);
        out[entry.name] = { { "dtype", name_of(entry.dtype) }, { "shape", entry.shape }, { "data_offsets", { begin, end } } };
    }
    std::string text = out.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');
    std::string length(8, '\0');
    for (size_t i = 0; i < 8; ++i) length[i] = static_cast<char>(static_cast<uint64_t>(text.size()) >> (8 * i));
    return length + text;
}

Contents contents(const Blob & file) {
    uint8_t  start[8];
    uint64_t length = 0;
    if (file.size() < sizeof start) throw Error("the file is too short");
    file.read(0, start, sizeof start);
    for (size_t i = 0; i < 8; ++i) length |= static_cast<uint64_t>(start[i]) << (8 * i);
    if (length > kMaxHeader || length > file.size() - sizeof start) throw Error("it is not a safetensors file");
    std::string text(static_cast<size_t>(length), '\0');
    file.read(sizeof start, text.data(), text.size());
    const uint64_t first = sizeof start + length, room = file.size() - first;
    Contents       out;
    try {
        const json header = json::parse(text);
        for (const auto & [name, value] : header.items()) {
            if (name == "__metadata__") {
                value.get_to(out.metadata);
                continue;
            }
            const auto begin = value.at("data_offsets").at(0).get<uint64_t>(), end = value.at("data_offsets").at(1).get<uint64_t>();
            if (begin > end || end > room) throw Error("the file is not complete");
            out.places[name] = { value.at("dtype").get<std::string>(), value.at("shape").get<Shape>(), first + begin, end - begin };
        }
    } catch (const json::exception & e) {
        throw Error(std::string("the header is wrong: ") + e.what());
    }
    return out;
}

Tensor read(const BlobPtr & file, const std::string & name, const Place & place) {
    for (const auto & [dtype, known] : kTypes) {
        if (place.dtype != known) continue;
        uint64_t count = 1;
        for (const int64_t d : place.shape) {
            if (d < 0 || (d > 0 && count > place.size / static_cast<uint64_t>(d))) throw Error("'" + name + "' has a wrong size");
            count *= static_cast<uint64_t>(d);
        }
        if (count * dtype_size(dtype) != place.size) throw Error("'" + name + "' has a wrong size");
        const uint8_t * data = file->data();
        if (data && (place.offset + reinterpret_cast<uintptr_t>(data)) % dtype_size(dtype) == 0) return Tensor(dtype, place.shape, const_cast<uint8_t *>(data + place.offset), std::const_pointer_cast<Blob>(file));
        Tensor out = Tensor::uninitialized(dtype, place.shape);
        if (place.size) file->read(place.offset, out.data(), static_cast<size_t>(place.size));
        return out;
    }
    throw Error("'" + name + "' has the unknown type " + place.dtype);
}

} // namespace transformers::safetensors
