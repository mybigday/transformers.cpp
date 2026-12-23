#include "tokenizer/pre_tokenizers/splitting.h"
#include "tokenizer/registry.h"

#include <array>
#include <optional>

namespace transformers::tokenizer {

namespace {

const std::array<char32_t, 256> & byte_characters() {
    static const auto table = [] {
        std::array<char32_t, 256> t{};
        char32_t                  next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            t[static_cast<size_t>(b)] = printable ? static_cast<char32_t>(b) : next++;
        }
        return t;
    }();
    return table;
}

// Writes the printable characters that GPT-2 uses for the bytes from `start` to `end`.
void write_bytes(Rewriter & out, size_t start, size_t end) {
    const auto s = out.source();
    for (size_t at = start; at < end; ++at) out.add(byte_characters()[static_cast<uint8_t>(s[at])], at);
}

// Nothing when a character does not stand for a byte.
std::optional<std::string> characters_to_bytes(const std::string & text) {
    static const auto table = [] {
        std::array<int, 512> t;
        t.fill(-1);
        for (size_t b = 0; b < 256; ++b) t[byte_characters()[b]] = static_cast<int>(b);
        return t;
    }();
    std::string out;
    for (const char32_t c : unicode::decode(text)) {
        if (c >= table.size() || table[c] < 0) return std::nullopt;
        out.push_back(static_cast<char>(table[c]));
    }
    return out;
}

PreTokenizer make_byte_level(const json & config) {
    const bool prefix = config.value("add_prefix_space", true), split = config.value("use_regex", true);
    static const unicode::Regex regex(R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)");
    return [=](Pieces & pieces) {
        const auto rewrite = [&](auto && write) {
            Rewriter out(pieces.text);
            for (Range & piece : pieces.ranges) {
                const size_t start = out.size();
                write(out, piece);
                piece = { start, out.size() };
            }
            out.finish();
        };
        if (prefix) {
            rewrite([&](Rewriter & out, const Range & piece) {
                if (pieces.text.text[piece.start] != ' ') out.add(U' ', piece.start);
                out.copy(piece.start, piece.end);
            });
        }
        if (split) split_regex(pieces, regex, false, Behavior::isolated);
        rewrite([](Rewriter & out, const Range & piece) { write_bytes(out, piece.start, piece.end); });
    };
}

Normalizer make_normalizer(const json &) {
    return [](AlignedText & text) {
        Rewriter out(text);
        write_bytes(out, 0, text.text.size());
        out.finish();
    };
}

// As a post-processor it only changes offsets.
PostProcessor make_post_processor(const json & config) {
    PostProcessor out;
    if (config.value("trim_offsets", true)) out.trims.push_back({ config.value("add_prefix_space", true) });
    return out;
}

Decoder make_decoder(const json &) {
    const auto decode = [](Tokens tokens) -> Tokens {
        std::string bytes;
        for (const auto & t : tokens) bytes += characters_to_bytes(t).value_or(t);
        return { unicode::sanitize(bytes) };
    };
    return { decode, characters_to_bytes };
}

} // namespace

TFCPP_REGISTER(byte_level) {
    registry.add_normalizer("ByteLevel", make_normalizer);
    registry.add_pre_tokenizer("ByteLevel", make_byte_level);
    registry.add_post_processor("ByteLevel", make_post_processor);
    registry.add_decoder("ByteLevel", make_decoder);
}

} // namespace transformers::tokenizer
