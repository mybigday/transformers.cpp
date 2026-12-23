#pragma once

#include "transformers/error.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace transformers::tokenizer {

inline uint64_t hash_mix(uint64_t h) {
    h ^= h >> 32;
    h *= 0xd6e8feb86659fd93u;
    return h ^ h >> 32;
}

inline uint64_t hash_text(std::string_view s) {
    uint64_t h = s.size() * 0x9e3779b97f4a7c15u;
    size_t   i = 0;
    for (; i + 8 <= s.size(); i += 8) {
        uint64_t part;
        std::memcpy(&part, s.data() + i, 8);
        h = hash_mix(h ^ part);
    }
    uint64_t rest = 0;
    if (i < s.size()) std::memcpy(&rest, s.data() + i, s.size() - i);
    return hash_mix(h ^ rest);
}

// Tokens and their ids. Lookups by std::string_view do not allocate, which std::unordered_map cannot do
// before C++20, and all text is in one block.
class Vocabulary {
public:
    void reserve(size_t count) {
        entries_.reserve(count);
        grow(count);
    }

    void add(std::string_view token, int64_t id) {
        if (id < 0 || id > INT32_MAX) throw Error("the vocabulary has an invalid id: " + std::to_string(id));
        if (text_.size() + token.size() > UINT32_MAX) throw Error("the vocabulary is too large");
        if ((entries_.size() + 1) * 2 > slots_.size()) grow(entries_.size() + 1);
        entries_.push_back({ static_cast<uint32_t>(text_.size()), static_cast<uint32_t>(token.size()), id });
        text_ += token;
        insert(entries_.size() - 1);
        longest_ = std::max(longest_, token.size());
    }

    // -1: none
    int64_t find(std::string_view token) const {
        if (slots_.empty() || token.size() > longest_) return -1;
        const uint64_t hash = hash_text(token);
        for (size_t i = hash & (slots_.size() - 1); slots_[i].entry != 0; i = (i + 1) & (slots_.size() - 1)) {
            const Slot & slot = slots_[i];
            if (slot.hash == static_cast<uint32_t>(hash >> 32) && this->token(entries_[slot.entry - 1]) == token) return entries_[slot.entry - 1].id;
        }
        return -1;
    }

    // After the last add(): makes text() work.
    void index_ids() {
        by_id_.resize(entries_.size());
        for (size_t i = 0; i < by_id_.size(); ++i) by_id_[i] = static_cast<uint32_t>(i);
        std::sort(by_id_.begin(), by_id_.end(), [&](uint32_t a, uint32_t b) { return entries_[a].id < entries_[b].id; });
    }
    std::optional<std::string_view> text(int64_t id) const {
        // Nearly always, the ids are 0, 1, 2, ...
        if (id >= 0 && static_cast<uint64_t>(id) < by_id_.size() && entries_[by_id_[static_cast<size_t>(id)]].id == id) return token(entries_[by_id_[static_cast<size_t>(id)]]);
        const auto it = std::lower_bound(by_id_.begin(), by_id_.end(), id, [&](uint32_t e, int64_t value) { return entries_[e].id < value; });
        if (it == by_id_.end() || entries_[*it].id != id) return std::nullopt;
        return token(entries_[*it]);
    }

    size_t size() const { return entries_.size(); }
    size_t longest() const { return longest_; } // in bytes

    template <class F> void for_each(F && f) const {
        for (const Entry & e : entries_) f(token(e), e.id);
    }

private:
    struct Entry {
        uint32_t start, length;
        int64_t  id;
    };
    struct Slot {
        uint32_t entry = 0; // index + 1; 0: free
        uint32_t hash  = 0;
    };

    std::string_view token(const Entry & e) const { return std::string_view(text_).substr(e.start, e.length); }

    void grow(size_t count) {
        size_t size = 16;
        while (size < count * 2) size *= 2;
        if (size <= slots_.size()) return;
        slots_.assign(size, {});
        for (size_t i = 0; i < entries_.size(); ++i) insert(i);
    }
    void insert(size_t entry) {
        const uint64_t hash = hash_text(token(entries_[entry]));
        size_t         i    = hash & (slots_.size() - 1);
        while (slots_[i].entry != 0) i = (i + 1) & (slots_.size() - 1);
        slots_[i] = { static_cast<uint32_t>(entry + 1), static_cast<uint32_t>(hash >> 32) };
    }

    std::string           text_;
    std::vector<Entry>    entries_;
    std::vector<Slot>     slots_;
    std::vector<uint32_t> by_id_; // indices of entries_
    size_t                longest_ = 0;
};

} // namespace transformers::tokenizer
