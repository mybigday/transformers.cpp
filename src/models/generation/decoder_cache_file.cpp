#include "models/generation/decoder_cache_file.h"

#include "models/generation/decoder_cache.h"
#include "transformers/error.h"
#include "utils/atomic_file.h"
#include "utils/safetensors.h"

#include <cstring>
#include <optional>
#include <utility>

namespace transformers {

namespace {

constexpr const char * kFormat      = "transformers.cpp decoder cache 1";
constexpr const char * kIds         = "input_ids";
constexpr const char * kCheckpoints = "checkpoint_lengths";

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

// Gives the file to `add` part by part, after its size to `begin`.
void DecoderCache::write(const std::function<void(size_t size)> & begin, const std::function<void(const void * data, size_t size)> & add) const {
    if (saved_) throw Error("the cache was loaded from a file and not used since, so there is nothing new to save");
    if (!state_ || state_->length == 0) throw Error("the cache is empty, so it cannot be saved");
    std::vector<size_t> checkpoints;
    auto                parts    = state_->parts(checkpoints);
    const auto          integers = [&](const char * name, std::vector<int64_t> values) {
        const Shape shape{ static_cast<int64_t>(values.size()) };
        parts.push_back({ name, DType::i64, shape, [shape, values = std::move(values)] { return Tensor::from(DType::i64, shape, values); } });
    };
    integers(kIds, state_->ids[0]);
    integers(kCheckpoints, { checkpoints.begin(), checkpoints.end() });

    std::vector<safetensors::Entry> entries;
    size_t                          size = 0;
    for (const auto & part : parts) {
        entries.push_back({ part.name, part.dtype, part.shape });
        size += element_count(part.shape) * dtype_size(part.dtype);
    }
    const std::string header = safetensors::header({ { "format", kFormat }, { "model", state_->model->identity() } }, entries);

    begin(header.size() + size);
    add(header.data(), header.size());
    for (const auto & part : parts) {
        const Tensor tensor = part.read();
        if (tensor.shape() != part.shape || tensor.dtype() != part.dtype) throw Error("the cache '" + part.name + "' has another shape than expected");
        if (tensor.count()) add(tensor.data(), tensor.bytes());
    }
}

Tensor DecoderCache::Saved::tensor(const std::string & name, DType dtype, const Shape & shape) const {
    const auto it = places.find(name);
    if (it == places.end()) fail("the file has no '" + name + "', which the model needs");
    const auto & place = it->second;
    if (place.dtype != safetensors::name_of(dtype) || place.shape != shape) fail("'" + name + "' is of another type or shape than the model takes");
    try {
        return safetensors::read(file, name, place);
    } catch (const Error & e) {
        fail(e.what());
    }
}

void DecoderCache::save(const std::filesystem::path & path) const {
    std::optional<AtomicFile> file;
    write([&](size_t) { file.emplace(path, true); }, [&](const void * data, size_t size) { file->write(data, size); }); // only for the owner: it tells what was said
    file->commit();
}

std::string DecoderCache::bytes() const {
    std::string out;
    write([&](size_t size) { out.reserve(size); }, [&](const void * data, size_t size) { out.append(static_cast<const char *>(data), size); });
    return out;
}

std::shared_ptr<DecoderCache> DecoderCache::load(const std::filesystem::path & path) { return load(open_file(path)); }

std::shared_ptr<DecoderCache> DecoderCache::load(BlobPtr file) {
    auto out    = std::make_shared<DecoderCache>();
    out->saved_ = std::make_unique<Saved>();
    Saved & s   = *out->saved_;
    s.file      = std::move(file);
    try {
        auto [metadata, places] = safetensors::contents(*s.file);
        if (metadata["format"] != kFormat) throw Error("the file is not one of DecoderCache::save(), or of another version");
        s.model  = metadata["model"];
        s.places = std::move(places);
    } catch (const Error & e) {
        fail(e.what());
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
