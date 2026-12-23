#pragma once

#include "transformers/error.h"
#include "transformers/source.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// The protobuf wire format, without schemas: reads and writes the fields of a message.
namespace transformers::protobuf {

// Reads a blob through a small window, so that skipped weights are never loaded.
class Reader {
public:
    // `what` is for errors: "invalid <what>: ..."
    explicit Reader(const Blob & blob, const char * what = "protobuf message") : blob_(blob), what_(what) {}

    [[noreturn]] void fail(const std::string & why) const { throw Error(std::string("invalid ") + what_ + ": " + why); }

    uint64_t size() const { return blob_.size(); }

    uint8_t byte(uint64_t pos) {
        if (pos < start_ || pos - start_ >= window_.size()) {
            if (pos >= blob_.size()) fail("unexpected end");
            window_.resize(static_cast<size_t>(std::min<uint64_t>(65536, blob_.size() - pos)));
            blob_.read(pos, window_.data(), window_.size());
            start_ = pos;
        }
        return window_[static_cast<size_t>(pos - start_)];
    }

    void append(uint64_t pos, uint64_t n, std::string & out) {
        if (n == 0) return;
        const size_t at = out.size();
        out.resize(at + static_cast<size_t>(n));
        if (pos >= start_ && pos - start_ <= window_.size() && n <= window_.size() - (pos - start_)) {
            std::memcpy(&out[at], window_.data() + (pos - start_), static_cast<size_t>(n));
        } else {
            blob_.read(pos, &out[at], static_cast<size_t>(n));
        }
    }

    std::string string(uint64_t pos, uint64_t n) {
        std::string s;
        append(pos, n, s);
        return s;
    }

private:
    const Blob &         blob_;
    const char *         what_;
    uint64_t             start_ = 0;
    std::vector<uint8_t> window_;
};

struct Field {
    uint32_t number = 0;
    uint32_t wire   = 0;
    uint64_t start  = 0; // of the tag
    uint64_t body   = 0; // of the payload (after the length, for wire type 2)
    uint64_t end    = 0;
    uint64_t value  = 0; // of a varint
};

inline uint64_t read_varint(Reader & in, uint64_t & pos, uint64_t end) {
    uint64_t v = 0;
    for (int shift = 0; shift < 70; shift += 7) {
        if (pos >= end) in.fail("truncated varint");
        const uint8_t b = in.byte(pos++);
        v |= static_cast<uint64_t>(b & 0x7f) << (shift & 63);
        if (!(b & 0x80)) return v;
    }
    in.fail("varint is too long");
}

inline Field read_field(Reader & in, uint64_t pos, uint64_t end) {
    Field f;
    f.start            = pos;
    const uint64_t tag = read_varint(in, pos, end);
    if (tag >> 32 || !(tag >> 3)) in.fail("bad field tag");
    f.number   = static_cast<uint32_t>(tag >> 3);
    f.wire     = static_cast<uint32_t>(tag & 7);
    uint64_t n = 0;
    switch (f.wire) {
        case 0:
            f.body  = pos;
            f.value = read_varint(in, pos, end);
            f.end   = pos;
            return f;
        case 1: n = 8; break;
        case 2: n = read_varint(in, pos, end); break;
        case 5: n = 4; break;
        default: in.fail("unsupported wire type " + std::to_string(f.wire));
    }
    if (n > end - pos) in.fail("a field is longer than its message");
    f.body = pos;
    f.end  = pos + n;
    return f;
}

// Calls `use` with each field of a message.
template <class Use>
void each(Reader & in, uint64_t pos, uint64_t end, const Use & use) {
    while (pos < end) {
        const Field f = read_field(in, pos, end);
        pos           = f.end;
        use(f);
    }
}

inline std::string text_of(Reader & in, const Field & f) {
    return in.string(f.body, f.end - f.body);
}

// Lists of numbers can be packed into one field, or have a field for each.
inline void read_integers(Reader & in, const Field & f, std::vector<int64_t> & out) {
    if (f.wire == 0) out.push_back(static_cast<int64_t>(f.value));
    for (uint64_t p = f.body; f.wire == 2 && p < f.end;) out.push_back(static_cast<int64_t>(read_varint(in, p, f.end)));
}

inline void put_varint(std::string & out, uint64_t v) {
    for (; v >= 0x80; v >>= 7) out.push_back(static_cast<char>(v | 0x80));
    out.push_back(static_cast<char>(v));
}

inline void put_bytes(std::string & out, uint32_t field, const std::string & bytes) {
    put_varint(out, field << 3 | 2);
    put_varint(out, bytes.size());
    out += bytes;
}

inline void put_entry(std::string & out, uint32_t field, const std::string & key, const std::string & value) {
    std::string entry;
    put_bytes(entry, 1, key);
    put_bytes(entry, 2, value);
    put_bytes(out, field, entry);
}

} // namespace transformers::protobuf
