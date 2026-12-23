#include "tokenizer/registry.h"

#include <algorithm>
#include <random>

namespace transformers::tokenizer {

namespace {

// From a pair of ids to the rank of its merge. Every pair of neighbours is looked up here, so this is
// a flat table and not a std::unordered_map.
class MergeTable {
public:
    void reserve(size_t count) {
        size_t size = 16;
        while (size < count * 2) size *= 2;
        slots_.assign(size, {});
    }
    void set(uint64_t pair, uint32_t rank) { *const_cast<Slot *>(find_slot(pair)) = { pair, rank }; }

    // kNone when the pair does not merge.
    static constexpr uint32_t kNone = UINT32_MAX;
    uint32_t                  find(uint64_t pair) const { return find_slot(pair)->rank; }

private:
    struct Slot {
        uint64_t pair = 0;
        uint32_t rank = kNone;
    };
    const Slot * find_slot(uint64_t pair) const {
        size_t i = hash_mix(pair) & (slots_.size() - 1);
        while (slots_[i].rank != kNone && slots_[i].pair != pair) i = (i + 1) & (slots_.size() - 1);
        return &slots_[i];
    }
    std::vector<Slot> slots_;
};

class Bpe final : public Model {
public:
    explicit Bpe(const json & config) {
        read_vocab(config);
        unk_            = unknown_id(config);
        prefix_         = string_or(config, "continuing_subword_prefix");
        suffix_         = string_or(config, "end_of_word_suffix");
        fuse_unk_       = config.value("fuse_unk", false);
        byte_fallback_  = config.value("byte_fallback", false);
        ignore_merges_  = config.value("ignore_merges", false);
        dropout_        = config.contains("dropout") && config["dropout"].is_number() ? config["dropout"].get<double>() : 0;
        const auto & merges = config.at("merges");
        merges_.reserve(merges.size());
        ranks_.reserve(merges.size());
        for (const auto & merge : merges) {
            std::string a, b;
            if (merge.is_string()) {
                const auto   s     = merge.get<std::string>();
                const size_t space = s.find(' ');
                if (space == std::string::npos) throw Error("tokenizer.json has an invalid merge: " + s);
                a = s.substr(0, space);
                b = s.substr(space + 1);
            } else {
                a = merge.at(0).get<std::string>();
                b = merge.at(1).get<std::string>();
            }
            const int64_t left = vocab.find(a), right = vocab.find(b);
            const int64_t joined = vocab.find(a + (starts_with(b, prefix_) ? b.substr(prefix_.size()) : b));
            // As transformers.js. That of M2M100 has a smaller vocabulary than the tokenizer that it was made of.
            if (left < 0 || right < 0 || joined < 0) continue;
            ranks_.set(key(left, right), static_cast<uint32_t>(merges_.size()));
            merges_.push_back({ static_cast<int32_t>(left), static_cast<int32_t>(right), static_cast<int32_t>(joined) });
        }
        characters_.assign(0x10000, -1);
        vocab.for_each([&](std::string_view token, int64_t id) {
            if (token.empty() || token.size() != unicode::length(token[0])) return;
            if (const char32_t c = unicode::at(token, 0); c < characters_.size() && prefix_.empty() && suffix_.empty()) characters_[c] = static_cast<int32_t>(id);
        });
    }

    void tokenize(std::string_view word, std::vector<Token> & out) const override {
        if (ignore_merges_) {
            if (const int64_t id = vocab.find(word); id >= 0) return out.push_back({ id, 0, word.size() });
        }

        std::vector<Symbol> symbols;
        split(word, symbols);
        if (symbols.empty()) return;
        symbols.back().next = -1;

        // Always applies the merge with the lowest rank, the leftmost first: rank << 32 | position.
        std::vector<uint64_t> queue, dropped; // `dropped` until the next merge that is not
        const auto            candidate = [&](int at) {
            const uint32_t rank = at < 0 || symbols[at].next < 0 ? MergeTable::kNone : ranks_.find(key(symbols[at].id, symbols[symbols[at].next].id));
            return rank == MergeTable::kNone ? kNoCandidate : static_cast<uint64_t>(rank) << 32 | static_cast<uint32_t>(at);
        };
        const auto push = [&](uint64_t c) {
            if (c == kNoCandidate) return;
            queue.push_back(c);
            std::push_heap(queue.begin(), queue.end(), std::greater<>());
        };
        for (int i = 0; i < static_cast<int>(symbols.size()); ++i) {
            if (const auto c = candidate(i); c != kNoCandidate) queue.push_back(c);
        }
        std::make_heap(queue.begin(), queue.end(), std::greater<>());
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), std::greater<>());
            const uint64_t c = queue.back();
            queue.pop_back();
            if (dropout_ > 0 && random() < dropout_) {
                dropped.push_back(c);
                continue;
            }
            for (const uint64_t d : dropped) push(d);
            dropped.clear();
            const Merge & merge = merges_[c >> 32];
            const int     at    = static_cast<int>(c & 0xffffffff);
            Symbol &      left  = symbols[at];
            const int     next  = left.next;
            if (left.id != merge.left || next < 0 || symbols[next].id != merge.right) continue; // out of date
            left.id   = merge.joined;
            left.end  = symbols[next].end;
            left.next = symbols[next].next;
            if (left.next >= 0) symbols[left.next].previous = at;
            symbols[next].id = -1;
            push(candidate(left.previous));
            push(candidate(at));
        }
        for (int i = 0; i >= 0; i = symbols[i].next) out.push_back({ symbols[i].id, symbols[i].start, symbols[i].end });
    }

private:
    struct Symbol {
        int32_t  id; // -1: became part of the one before
        uint32_t start, end;
        int      previous, next;
    };

    // Into characters, or what stands for the ones that the vocabulary does not have.
    void split(std::string_view word, std::vector<Symbol> & symbols) const {
        symbols.reserve(word.size());
        const auto push = [&](const Token & t) {
            const int i = static_cast<int>(symbols.size());
            symbols.push_back({ static_cast<int32_t>(t.id), static_cast<uint32_t>(t.start), static_cast<uint32_t>(t.end), i - 1, i + 1 });
        };
        bool               last_unknown = false;
        std::string        text;
        std::vector<Token> bytes;
        for (size_t start = 0, end = 0; start < word.size(); start = end) {
            end          = start + unicode::length(word[start]);
            auto symbol  = word.substr(start, end - start);
            if ((start > 0 && !prefix_.empty()) || (end >= word.size() && !suffix_.empty())) {
                text.assign(start > 0 ? prefix_ : "").append(symbol);
                if (end >= word.size()) text += suffix_;
                symbol = text;
            }
            const char32_t c = unicode::at(word, start);
            if (const int64_t id = c < characters_.size() && prefix_.empty() && suffix_.empty() ? characters_[c] : vocab.find(symbol); id >= 0) {
                push({ id, start, end });
                last_unknown = false;
                continue;
            }
            bytes.clear();
            if (byte_fallback_ && append_bytes(word, start, end, bytes)) {
                for (const Token & b : bytes) push(b);
                last_unknown = false;
            } else if (unk_ >= 0) {
                if (fuse_unk_ && last_unknown) symbols.back().end = static_cast<uint32_t>(end);
                else push({ unk_, start, end });
                last_unknown = true;
            }
        }
    }

    static double random() {
        thread_local std::mt19937 generator{ std::random_device{}() };
        return std::uniform_real_distribution<double>()(generator);
    }

    struct Merge {
        int32_t left, right, joined;
    };
    static constexpr uint64_t kNoCandidate = UINT64_MAX;
    static uint64_t key(int64_t a, int64_t b) { return static_cast<uint64_t>(a) << 32 | static_cast<uint32_t>(b); }

    std::vector<Merge>   merges_; // by rank
    MergeTable           ranks_;
    std::vector<int32_t> characters_; // the ids of the first 65536; unused with a prefix or a suffix
    std::string          prefix_, suffix_;
    int64_t              unk_;
    bool                 fuse_unk_, byte_fallback_, ignore_merges_;
    double               dropout_; // the probability of leaving out a merge
};

} // namespace

TFCPP_REGISTER(bpe) {
    registry.add_model("BPE", [](const json & config) -> std::unique_ptr<Model> { return std::make_unique<Bpe>(config); });
}

} // namespace transformers::tokenizer
