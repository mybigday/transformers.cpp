#include "tflite/external_weights.h"

#include "tflite/schema.h"
#include "utils/string.h"

#include <algorithm>
#include <set>

namespace transformers::tflite {

namespace {

// Adds to the end of a FlatBuffer. Offsets only go forward, so what is added can be used in place of what is there.
class Appender {
public:
    explicit Appender(std::string & out) : out_(out) {}

    template <typename T> void put(T value) { out_.append(reinterpret_cast<const char *>(&value), sizeof(T)); }
    uint64_t                   align(size_t n) {
        while (out_.size() % n) out_.push_back(0);
        if (out_.size() >= INT32_MAX) throw Error("the model is too large");
        return out_.size();
    }
    // The offset at `from` leads to `to`.
    void link(uint64_t from, uint64_t to) {
        const auto offset = static_cast<uint32_t>(to - from);
        out_.replace(static_cast<size_t>(from), 4, reinterpret_cast<const char *>(&offset), 4);
    }
    uint64_t string(const std::string & text) {
        const uint64_t at = align(4);
        put(static_cast<uint32_t>(text.size()));
        out_ += text;
        out_.push_back(0);
        return at;
    }
    uint64_t vtable(std::initializer_list<uint16_t> entries) {
        const uint64_t at = align(4);
        for (const uint16_t e : entries) put(e);
        return at;
    }

private:
    std::string & out_;
};

} // namespace

std::vector<std::string> weight_files(const Blob & blob) {
    const Buffer          buffer  = bytes_of(blob);
    const Table           model   = Table::root(buffer);
    const Vector          groups  = model.vector(kGroups), buffers = model.vector(kBuffers);
    std::set<std::string> names;
    for (uint32_t i = 0; i < buffers.count; ++i) {
        const auto group = model.element(buffers, i).get<uint32_t>(kGroup);
        if (group >= groups.count) throw Error("invalid LiteRT model: weights are in a file without a name");
        names.insert(model.element(groups, group).string(0));
    }
    return { names.begin(), names.end() };
}

std::string place_weights(const Blob & blob, const std::function<FileRegion(const std::string & file)> & place) {
    const Buffer buffer = bytes_of(blob);
    const Table  model  = Table::root(buffer);
    const Vector groups = model.vector(kGroups), buffers = model.vector(kBuffers);

    std::vector<std::optional<FileRegion>> places(groups.count);
    for (uint32_t i = 0; i < buffers.count; ++i) {
        const Table b     = model.element(buffers, i);
        const auto  group = b.get<uint32_t>(kGroup);
        if (group >= groups.count) throw Error("invalid LiteRT model: weights are in a file without a name");
        const std::string name = model.element(groups, group).string(0);
        if (!places[group]) places[group] = place(name);
        const auto offset = b.get<uint64_t>(kOffset), length = b.get<uint64_t>(kLength);
        if (offset > places[group]->size || length > places[group]->size - offset) throw Error("weights are past the end of '" + name + "'");
    }

    std::string out;
    out.reserve(static_cast<size_t>(blob.size()) + 4096 + size_t(buffers.count) * 64);
    out.assign(reinterpret_cast<const char *>(blob.data()), static_cast<size_t>(blob.size()));
    Appender add(out);

    const uint64_t name_only = add.vtable({ 6, 8, 4 });
    for (uint32_t i = 0; i < groups.count; ++i) {
        if (!places[i]) continue;
        const uint64_t table = add.align(4);
        add.put(static_cast<int32_t>(table - name_only));
        add.put(uint32_t(0));
        add.link(table + 4, add.string(utf8(std::filesystem::absolute(places[i]->path))));
        add.link(groups.begin + 4 * uint64_t(i), table);
    }
    // vtable offset, id, offset (8 bytes), length (8), group, packing
    const uint64_t all = add.vtable({ 14, 32, 4, 24, 8, 16, 28 }), unpacked = add.vtable({ 12, 32, 4, 24, 8, 16 });
    for (uint32_t i = 0; i < buffers.count; ++i) {
        const Table       b       = model.element(buffers, i);
        const std::string packing = b.string(kPacking);
        const auto        group   = b.get<uint32_t>(kGroup);
        const uint64_t    table   = add.align(8);
        add.put(static_cast<int32_t>(table - (packing.empty() ? unpacked : all)));
        add.put(b.get<uint32_t>(kId));
        add.put(b.get<uint64_t>(kOffset) + places[group]->offset);
        add.put(b.get<uint64_t>(kLength));
        add.put(group);
        add.put(uint32_t(0));
        if (!packing.empty()) add.link(table + 28, add.string(packing));
        add.link(buffers.begin + 4 * uint64_t(i), table);
    }
    add.align(16);
    return out;
}

} // namespace transformers::tflite
