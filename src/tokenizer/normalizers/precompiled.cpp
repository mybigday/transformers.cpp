#include "tokenizer/registry.h"

#include <algorithm>
#include <memory>
#include <optional>

namespace transformers::tokenizer {

namespace {

std::string base64_decode(const std::string & s) {
    std::string out;
    uint32_t    bits  = 0;
    int         count = 0;
    for (const char c : s) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+') v = 62;
        else if (c == '/') v = 63;
        else if (c == '=') break;
        else throw Error("invalid base64 in tokenizer.json");
        bits = bits << 6 | static_cast<uint32_t>(v);
        if ((count += 6) >= 8) {
            count -= 8;
            out.push_back(static_cast<char>(bits >> count));
        }
    }
    return out;
}

// The normalization table of SentencePiece: a double-array trie (as in darts-clone) from text to an
// offset in a list of NUL-terminated replacements.
class CharsMap {
public:
    explicit CharsMap(const std::string & blob) {
        const auto u32 = [&](size_t at) {
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(static_cast<uint8_t>(blob[at + i])) << (8 * i);
            return v;
        };
        if (blob.size() < 4) throw Error("invalid precompiled_charsmap");
        const size_t size = u32(0);
        if (size % 4 != 0 || size == 0 || size > blob.size() - 4) throw Error("invalid precompiled_charsmap");
        for (size_t i = 0; i < size; i += 4) trie_.push_back(u32(4 + i));
        replacements_ = blob.substr(4 + size);
    }

    // As in the reference implementation, the shortest prefix that is in the table decides, and the
    // whole of `text` is replaced.
    std::optional<std::string_view> find(std::string_view text) const {
        size_t node = offset(trie_[0]);
        for (const char ch : text) {
            const auto c = static_cast<uint8_t>(ch);
            if (c == 0) break;
            node ^= c;
            if (node >= trie_.size()) return std::nullopt;
            const uint32_t unit = trie_[node];
            if ((unit & (1u << 31 | 0xff)) != c) return std::nullopt;
            node ^= offset(unit);
            if (node >= trie_.size()) return std::nullopt;
            if (unit >> 8 & 1) {
                const size_t start = trie_[node] & 0x7fffffff;
                if (start >= replacements_.size()) return std::nullopt;
                return std::string_view(replacements_.c_str() + start);
            }
        }
        return std::nullopt;
    }

private:
    static size_t offset(uint32_t unit) { return static_cast<size_t>(unit >> 10) << ((unit & 1u << 9) >> 6); }

    std::vector<uint32_t> trie_;
    std::string           replacements_;
};

void replace(std::vector<Rewriter::Change> & changes, std::string_view from, std::string_view to) {
    const auto count = [](std::string_view s) { return static_cast<int>(s.size()) - static_cast<int>(std::count_if(s.begin(), s.end(), unicode::is_continuation)); };
    const int  added = count(to) - count(from);
    for (size_t i = 0; i < to.size(); i += unicode::length(to[i])) changes.push_back({ unicode::at(to, i), 0 });
    for (size_t i = changes.size(); added > 0 && i > changes.size() - static_cast<size_t>(added); --i) changes[i - 1].extra = 1;
    // Where nothing takes its place, the character before stands for it, also when that is not in `to`.
    if (added < 0 && !changes.empty()) changes.back().extra += added;
}

Normalizer make_precompiled(const json & config) {
    const std::string blob = base64_decode(string_or(config, "precompiled_charsmap"));
    if (blob.empty()) return [](AlignedText &) {};
    return [map = std::make_shared<CharsMap>(blob)](AlignedText & text) {
        Rewriter                      out(text);
        std::vector<Rewriter::Change> changes;
        bool                          modified = false;
        for (const auto grapheme : unicode::graphemes(out.source())) {
            if (grapheme.size() < 6) {
                if (const auto to = map->find(grapheme)) {
                    replace(changes, grapheme, *to);
                    modified = true;
                    continue;
                }
            }
            for (size_t i = 0; i < grapheme.size();) {
                const auto c = grapheme.substr(i, unicode::length(grapheme[i]));
                if (const auto to = map->find(c)) {
                    replace(changes, c, *to);
                    modified = true;
                } else {
                    changes.push_back({ unicode::at(c, 0), 0 });
                }
                i += c.size();
            }
        }
        if (!modified) return;
        out.add(changes, 0);
        out.finish();
    };
}

} // namespace

TFCPP_REGISTER(precompiled) {
    registry.add_normalizer("Precompiled", make_precompiled);
}

} // namespace transformers::tokenizer
