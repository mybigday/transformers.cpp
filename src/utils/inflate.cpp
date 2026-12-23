#include "utils/inflate.h"

#include "transformers/error.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace transformers {

namespace {

[[noreturn]] void fail(const char * why) { throw Error(std::string("cannot unpack zlib data: ") + why); }

class Bits {
public:
    Bits(const uint8_t * data, size_t length) : at_(data), end_(data + length) {}

    // Up to 16 bits, the lowest first
    uint32_t take(int count) {
        fill(count);
        if (count > held_) fail("unexpected end");
        const uint32_t out = static_cast<uint32_t>(bits_ & ((uint64_t(1) << count) - 1));
        drop(count);
        return out;
    }
    // The next bits, with zeros after the end
    uint32_t peek(int count) {
        fill(count);
        return static_cast<uint32_t>(bits_ & ((uint64_t(1) << count) - 1));
    }
    void drop(int count) {
        if (count > held_) fail("unexpected end");
        bits_ >>= count;
        held_ -= count;
    }
    void to_byte() { drop(held_ % 8); }

private:
    void fill(int count) {
        while (held_ < count && at_ != end_) {
            bits_ |= uint64_t(*at_++) << held_;
            held_ += 8;
        }
    }

    const uint8_t * at_;
    const uint8_t * end_;
    uint64_t        bits_ = 0;
    int             held_ = 0;
};

// Huffman codes. The table has the symbol and the length for each value of the next 15 bits or fewer.
class Codes {
public:
    Codes(const uint8_t * lengths, size_t count) {
        int used[16] = {};
        for (size_t i = 0; i < count; ++i) ++used[lengths[i]];
        used[0] = 0;
        longest_ = 15;
        while (longest_ > 1 && !used[longest_]) --longest_;
        uint32_t next[16] = {}, code = 0;
        for (int n = 1; n <= 15; ++n) {
            code    = (code + static_cast<uint32_t>(used[n - 1])) << 1;
            next[n] = code;
            if (code + static_cast<uint32_t>(used[n]) > (1u << n)) fail("bad code lengths");
        }
        table_.assign(size_t(1) << longest_, 0);
        for (size_t i = 0; i < count; ++i) {
            const int n = lengths[i];
            if (!n) continue;
            uint32_t reversed = 0;
            for (uint32_t c = next[n]++, k = 0; k < static_cast<uint32_t>(n); ++k, c >>= 1) reversed = reversed << 1 | (c & 1);
            for (size_t at = reversed; at < table_.size(); at += size_t(1) << n) table_[at] = static_cast<uint16_t>(i << 4 | static_cast<size_t>(n));
        }
    }

    uint32_t next(Bits & in) const {
        const uint16_t entry = table_[in.peek(longest_)];
        if (!entry) fail("bad code");
        in.drop(entry & 15);
        return entry >> 4;
    }

private:
    int                   longest_;
    std::vector<uint16_t> table_;
};

uint32_t adler32(const std::string & text) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < text.size();) {
        for (const size_t end = std::min(text.size(), i + 5552); i < end; ++i) b += a += static_cast<uint8_t>(text[i]); // cannot overflow before
        a %= 65521;
        b %= 65521;
    }
    return b << 16 | a;
}

} // namespace

std::string inflate(const void * data, size_t length, size_t size) {
    Bits           in(static_cast<const uint8_t *>(data), length);
    const uint32_t method = in.take(8), flags = in.take(8);
    if ((method & 15) != 8 || (method << 8 | flags) % 31 != 0 || (flags & 32)) fail("not zlib data");

    std::string out;
    if (size / 1032 > length) fail("wrong size"); // the most that the format can do
    out.reserve(size);
    const auto room = [&](size_t n) {
        if (n > size - out.size()) fail("wrong size");
    };
    for (bool last = false; !last;) {
        last                = in.take(1);
        const uint32_t type = in.take(2);
        if (type == 0) {
            in.to_byte();
            const uint32_t n = in.take(16);
            if ((in.take(16) ^ 0xffff) != n) fail("bad block");
            room(n);
            for (uint32_t i = 0; i < n; ++i) out.push_back(static_cast<char>(in.take(8)));
            continue;
        }
        if (type == 3) fail("bad block");
        uint8_t lengths[320] = {};
        size_t  literals = 288, distances = 30;
        if (type == 1) {
            for (size_t i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            std::fill_n(lengths + 288, 30, uint8_t(5));
        } else {
            static const uint8_t kOrder[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
            literals                        = in.take(5) + 257;
            distances                       = in.take(5) + 1;
            const uint32_t count            = in.take(4) + 4;
            uint8_t        meta[19]         = {};
            for (uint32_t i = 0; i < count; ++i) meta[kOrder[i]] = static_cast<uint8_t>(in.take(3));
            const Codes codes(meta, 19);
            for (size_t i = 0; i < literals + distances;) {
                const uint32_t symbol = codes.next(in);
                uint8_t        value  = 0;
                size_t         repeat = 1;
                if (symbol < 16) {
                    value = static_cast<uint8_t>(symbol);
                } else if (symbol == 16) {
                    if (i == 0) fail("bad code lengths");
                    value  = lengths[i - 1];
                    repeat = 3 + in.take(2);
                } else {
                    repeat = symbol == 17 ? 3 + in.take(3) : 11 + in.take(7);
                }
                if (repeat > literals + distances - i) fail("bad code lengths");
                std::fill_n(lengths + i, repeat, value);
                i += repeat;
            }
        }
        const Codes literal(lengths, literals), distance(lengths + literals, distances);
        for (;;) {
            const uint32_t symbol = literal.next(in);
            if (symbol < 256) {
                room(1);
                out.push_back(static_cast<char>(symbol));
                continue;
            }
            if (symbol == 256) break;
            static const uint16_t kLength[29]   = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
            static const uint16_t kDistance[30] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
            const uint32_t        l             = symbol - 257;
            if (l >= 29) fail("bad length");
            const size_t   n = kLength[l] + in.take(l < 8 || l == 28 ? 0 : static_cast<int>(l / 4 - 1));
            const uint32_t d = distance.next(in);
            if (d >= 30) fail("bad distance");
            const size_t back = kDistance[d] + in.take(d < 4 ? 0 : static_cast<int>(d / 2 - 1));
            if (back > out.size()) fail("bad distance");
            room(n);
            for (size_t i = 0; i < n; ++i) out.push_back(out[out.size() - back]);
        }
    }
    if (out.size() != size) fail("wrong size");
    in.to_byte();
    uint32_t sum = 0;
    for (int i = 0; i < 4; ++i) sum = sum << 8 | in.take(8);
    if (sum != adler32(out)) fail("wrong checksum");
    return out;
}

} // namespace transformers
