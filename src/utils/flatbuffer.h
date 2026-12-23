#pragma once

#include "transformers/error.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

// The FlatBuffers format, as far as LiteRT files need it. Every read is checked, so a bad file is an Error.
namespace transformers::flatbuffer {

class Buffer {
public:
    Buffer(const void * data, size_t size) : data_(static_cast<const uint8_t *>(data)), size_(size) {}

    template <typename T> T read(uint64_t at) const {
        if (at > size_ || sizeof(T) > size_ - at) throw Error("invalid FlatBuffer: unexpected end");
        T out;
        std::memcpy(&out, data_ + at, sizeof(T));
        return out;
    }
    uint64_t follow(uint64_t at) const { return at + read<uint32_t>(at); } // an offset to a table, vector or string

    std::string string(uint64_t at) const {
        const uint64_t length = read<uint32_t>(at);
        if (length > size_ - at - 4) throw Error("invalid FlatBuffer: unexpected end");
        return std::string(reinterpret_cast<const char *>(data_) + at + 4, static_cast<size_t>(length));
    }

private:
    const uint8_t * data_;
    uint64_t        size_;
};

struct Vector {
    uint64_t begin = 0; // of the elements
    uint32_t count = 0;
};

// Fields are by their number in the schema, from 0. One that is absent has the default value.
class Table {
public:
    Table(const Buffer & buffer, uint64_t at) : buffer_(&buffer), at_(at) {}
    static Table root(const Buffer & buffer) { return Table(buffer, buffer.follow(0)); }

    // Where the field is; 0 when absent
    uint64_t find(uint32_t field) const {
        const int64_t vtable = static_cast<int64_t>(at_) - buffer_->read<int32_t>(at_);
        if (vtable < 0) throw Error("invalid FlatBuffer: bad table");
        const uint64_t slot = 4 + 2 * uint64_t(field);
        if (slot + 2 > buffer_->read<uint16_t>(static_cast<uint64_t>(vtable))) return 0;
        const uint16_t offset = buffer_->read<uint16_t>(static_cast<uint64_t>(vtable) + slot);
        return offset ? at_ + offset : 0;
    }

    template <typename T> T get(uint32_t field, T fallback = {}) const {
        const uint64_t at = find(field);
        return at ? buffer_->read<T>(at) : fallback;
    }
    std::optional<Table> table(uint32_t field) const {
        const uint64_t at = find(field);
        return at ? std::optional<Table>(Table(*buffer_, buffer_->follow(at))) : std::nullopt;
    }
    std::string string(uint32_t field) const {
        const uint64_t at = find(field);
        return at ? buffer_->string(buffer_->follow(at)) : std::string();
    }
    // A vector of tables, and element i of it
    Vector vector(uint32_t field) const {
        const uint64_t at = find(field);
        if (!at) return {};
        const uint64_t begin = buffer_->follow(at);
        const Vector   out{ begin + 4, buffer_->read<uint32_t>(begin) };
        if (out.count) buffer_->read<uint32_t>(begin + 4 * uint64_t(out.count)); // so that the count can be trusted
        return out;
    }
    Table element(const Vector & vector, uint32_t i) const { return Table(*buffer_, buffer_->follow(vector.begin + 4 * uint64_t(i))); }

private:
    const Buffer * buffer_;
    uint64_t       at_;
};

} // namespace transformers::flatbuffer
