#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

// The byte that a token like <0xE4> stands for.
std::optional<std::string> byte_of(const std::string & t) {
    const auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
    if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>' || hex(t[3]) < 0 || hex(t[4]) < 0) return std::nullopt;
    return std::string(1, static_cast<char>(hex(t[3]) * 16 + hex(t[4])));
}

Tokens join_bytes(Tokens tokens) {
    Tokens      out;
    std::string bytes;
    const auto  flush = [&] {
        if (bytes.empty()) return;
        // All or nothing, as in the reference implementation.
        if (unicode::sanitize(bytes) == bytes) {
            out.push_back(bytes);
        } else {
            for (size_t i = 0; i < bytes.size(); ++i) out.push_back("\xef\xbf\xbd");
        }
        bytes.clear();
    };
    for (auto & t : tokens) {
        if (const auto byte = byte_of(t)) {
            bytes += *byte;
        } else {
            flush();
            out.push_back(std::move(t));
        }
    }
    flush();
    return out;
}

Decoder make_byte_fallback(const json &) { return { join_bytes, byte_of }; }

} // namespace

TFCPP_REGISTER(byte_fallback) {
    registry.add_decoder("ByteFallback", make_byte_fallback);
}

} // namespace transformers::tokenizer
