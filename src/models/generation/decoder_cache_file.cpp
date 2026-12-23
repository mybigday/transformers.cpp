#include "models/generation/decoder_cache_file.h"

#include "models/generation/decoder_cache.h"
#include "nlohmann/json.hpp"
#include "transformers/error.h"
#include "utils/atomic_file.h"

#include <cstring>
#include <utility>

namespace transformers {

namespace {

using nlohmann::json;

constexpr const char * kFormat      = "transformers.cpp decoder cache 1";
constexpr const char * kIds         = "input_ids";
constexpr const char * kCheckpoints = "checkpoint_lengths";
constexpr uint64_t     kMaxHeader   = 100'000'000; // as safetensors has it

const char * name_of(DType dtype) {
    switch (dtype) {
        case DType::f16: return "F16";
        case DType::bf16: return "BF16";
        case DType::f32: return "F32";
        case DType::f64: return "F64";
        case DType::i8: return "I8";
        case DType::u8: return "U8";
        case DType::i16: return "I16";
        case DType::u16: return "U16";
        case DType::i32: return "I32";
        case DType::u32: return "U32";
        case DType::i64: return "I64";
        case DType::u64: return "U64";
        case DType::boolean: return "BOOL";
        default: throw Error(std::string("a cache of type ") + dtype_name(dtype) + " cannot be saved");
    }
}

[[noreturn]] void fail(const std::string & why) { throw Error("cannot load the cache: " + why); }

std::vector<int64_t> integers_of(const DecoderCache::Saved & saved, const char * name) {
    const auto it = saved.places.find(name);
    if (it == saved.places.end() || it->second.shape.size() != 1) fail(std::string("the file has no '") + name + "'");
    const Tensor         tensor = saved.tensor(name, DType::i64, it->second.shape);
    std::vector<int64_t> out(tensor.count());
    if (!out.empty()) std::memcpy(out.data(), tensor.data(), tensor.bytes());
    return out;
}

} // namespace

void write_decoder_cache(const std::filesystem::path & path, const std::string & model, const std::vector<int64_t> & ids, const std::vector<size_t> & checkpoints, std::vector<CachePart> parts) {
    const auto add = [&](const char * name, std::vector<int64_t> values) {
        const Shape shape{ static_cast<int64_t>(values.size()) };
        parts.push_back({ name, DType::i64, shape, [shape, values = std::move(values)] { return Tensor::from(DType::i64, shape, values); } });
    };
    add(kIds, ids);
    add(kCheckpoints, { checkpoints.begin(), checkpoints.end() });

    json     header{ { "__metadata__", { { "format", kFormat }, { "model", model } } } };
    uint64_t end = 0;
    for (const auto & part : parts) {
        const uint64_t begin = end;
        end += static_cast<uint64_t>(element_count(part.shape)) * dtype_size(part.dtype);
        header[part.name] = { { "dtype", name_of(part.dtype) }, { "shape", part.shape }, { "data_offsets", { begin, end } } };
    }
    std::string text = header.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');
    uint8_t length[8];
    for (size_t i = 0; i < 8; ++i) length[i] = static_cast<uint8_t>(static_cast<uint64_t>(text.size()) >> (8 * i));

    AtomicFile file(path, true); // it tells what was said
    file.write(length, sizeof length);
    file.write(text.data(), text.size());
    for (const auto & part : parts) {
        const Tensor tensor = part.read();
        if (tensor.shape() != part.shape || tensor.dtype() != part.dtype) throw Error("the cache '" + part.name + "' has another shape than expected");
        if (tensor.count()) file.write(tensor.data(), tensor.bytes());
    }
    file.commit();
}

Tensor DecoderCache::Saved::tensor(const std::string & name, DType dtype, const Shape & shape) const {
    const auto it = places.find(name);
    if (it == places.end()) fail("the file has no '" + name + "', which the model needs");
    const Place & place = it->second;
    if (place.dtype != name_of(dtype) || place.shape != shape) fail("'" + name + "' is of another type or shape than the model takes");
    if (element_count(shape) * dtype_size(dtype) != place.size) fail("'" + name + "' has a wrong size");
    if (const uint8_t * data = file->data()) return Tensor(dtype, shape, const_cast<uint8_t *>(data + place.offset), std::const_pointer_cast<Blob>(file));
    Tensor out = Tensor::uninitialized(dtype, shape);
    if (place.size) file->read(place.offset, out.data(), static_cast<size_t>(place.size));
    return out;
}

void DecoderCache::save(const std::filesystem::path & path) const {
    if (saved_) throw Error("the cache was loaded from a file and not used since, so there is nothing new to save");
    if (!state_ || state_->length == 0) throw Error("the cache is empty, so it cannot be saved");
    std::vector<size_t> checkpoints;
    auto                parts = state_->parts(checkpoints);
    write_decoder_cache(path, state_->model->identity(), state_->ids[0], checkpoints, std::move(parts));
}

std::shared_ptr<DecoderCache> DecoderCache::load(const std::filesystem::path & path) {
    auto out    = std::make_shared<DecoderCache>();
    out->saved_ = std::make_unique<Saved>();
    Saved & s   = *out->saved_;
    s.file      = open_file(path);
    uint8_t  start[8];
    uint64_t length = 0;
    if (s.file->size() < sizeof start) fail("the file is too short");
    s.file->read(0, start, sizeof start);
    for (size_t i = 0; i < 8; ++i) length |= static_cast<uint64_t>(start[i]) << (8 * i);
    if (length > kMaxHeader || length > s.file->size() - sizeof start) fail("it is not a safetensors file");
    std::string text(static_cast<size_t>(length), '\0');
    s.file->read(sizeof start, text.data(), text.size());
    const uint64_t first = sizeof start + length, room = s.file->size() - first;
    try {
        const json header   = json::parse(text);
        const auto metadata = header.find("__metadata__");
        if (metadata == header.end() || metadata->value("format", "") != kFormat) fail("the file is not one of DecoderCache::save(), or of another version");
        s.model = metadata->value("model", "");
        for (const auto & [name, value] : header.items()) {
            if (name == "__metadata__") continue;
            const auto begin = value.at("data_offsets").at(0).get<uint64_t>(), end = value.at("data_offsets").at(1).get<uint64_t>();
            if (begin > end || end > room) fail("the file is not complete");
            s.places[name] = { value.at("dtype").get<std::string>(), value.at("shape").get<Shape>(), first + begin, end - begin };
        }
    } catch (const json::exception & e) {
        fail(std::string("the header is wrong: ") + e.what());
    }
    s.ids = integers_of(s, kIds);
    if (s.ids.empty()) fail("it has no tokens");
    for (const int64_t at : integers_of(s, kCheckpoints)) {
        if (at <= 0 || static_cast<size_t>(at) > s.ids.size() || (!s.checkpoints.empty() && static_cast<size_t>(at) < s.checkpoints.back())) fail("a checkpoint has a wrong place");
        s.checkpoints.push_back(static_cast<size_t>(at));
    }
    return out;
}

} // namespace transformers
