#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace transformers {

// 128 bits, so that two things never look the same by accident. The numbers are the primes of xxHash.
class Hash {
public:
    void add(const void * data, size_t bytes) {
        const auto * from = static_cast<const uint8_t *>(data);
        size_t       i    = 0;
        for (; i + 32 <= bytes; i += 32) {
            uint64_t words[4];
            std::memcpy(words, from + i, 32);
            for (size_t k = 0; k < 4; ++k) lanes_[k] = mix(lanes_[k], words[k]);
        }
        uint64_t last[4] = { 0, 0, 0, bytes };
        std::memcpy(last, from + i, std::min<size_t>(bytes - i, 24));
        if (bytes - i > 24) {
            for (size_t k = 0; k < 4; ++k) lanes_[k] = mix(lanes_[k], last[k]);
            std::memset(last, 0, sizeof(last));
            std::memcpy(last, from + i + 24, bytes - i - 24);
            last[3] = bytes;
        }
        for (size_t k = 0; k < 4; ++k) lanes_[k] = mix(lanes_[k], last[k]);
    }
    std::array<uint64_t, 2> key() const {
        std::array<uint64_t, 2> out{ lanes_[0], lanes_[1] };
        for (size_t round = 0; round < 2; ++round) {
            for (size_t k = 0; k < 4; ++k) {
                out[0] = mix(out[0], lanes_[k]);
                out[1] = mix(out[1] ^ kSecond, lanes_[3 - k] + round);
            }
        }
        for (auto & x : out) {
            x = (x ^ (x >> 33)) * kSecond;
            x = (x ^ (x >> 29)) * kThird;
            x ^= x >> 32;
        }
        return out;
    }

    std::string text() const { // the key in hexadecimal
        std::string out;
        for (const uint64_t half : key()) {
            for (int bits = 60; bits >= 0; bits -= 4) out += "0123456789abcdef"[(half >> bits) & 15];
        }
        return out;
    }

private:
    static constexpr uint64_t kFirst = 0x9E3779B185EBCA87, kSecond = 0xC2B2AE3D27D4EB4F, kThird = 0x165667B19E3779F9;

    static uint64_t mix(uint64_t lane, uint64_t word) {
        lane += word * kSecond;
        return ((lane << 31) | (lane >> 33)) * kFirst;
    }

    std::array<uint64_t, 4> lanes_{ 1, 2, 3, 4 };
};

} // namespace transformers
