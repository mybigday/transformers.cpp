#include "tokenizer/registry.h"

#include <algorithm>
#include <limits>

namespace transformers::tokenizer {

namespace {

// Finds the tokens that a text starts with in one pass over the text.
class Trie {
public:
    explicit Trie(const Vocabulary & vocab) {
        struct Item {
            std::string_view text;
            int64_t          id;
        };
        std::vector<Item> items;
        items.reserve(vocab.size());
        vocab.for_each([&](std::string_view text, int64_t id) { items.push_back({ text, id }); });
        std::sort(items.begin(), items.end(), [](const Item & a, const Item & b) { return a.text != b.text ? a.text < b.text : a.id < b.id; });

        // Level by level, so the children of a node are next to each other.
        struct Range {
            size_t start, end, depth; // the items below a node
        };
        std::vector<Range> ranges{ { 0, items.size(), 0 } };
        nodes_.push_back({});
        for (size_t n = 0; n < nodes_.size(); ++n) {
            auto [start, end, depth] = ranges[n];
            for (; start < end && items[start].text.size() == depth; ++start) nodes_[n].id = static_cast<int32_t>(items[start].id);
            nodes_[n].children = static_cast<uint32_t>(nodes_.size());
            while (start < end) {
                const char c    = items[start].text[depth];
                size_t     next = start + 1;
                while (next < end && items[next].text[depth] == c) ++next;
                Node child;
                child.byte = static_cast<uint8_t>(c);
                nodes_.push_back(child);
                ranges.push_back({ start, next, depth + 1 });
                ++nodes_[n].count;
                start = next;
            }
        }
    }

    // Calls f(length, id) for each token, the shortest first.
    template <class F> void prefixes(std::string_view text, F && f) const {
        const Node * node = &nodes_[0];
        for (size_t i = 0; i < text.size(); ++i) {
            const Node * child = nodes_.data() + node->children, * end = child + node->count;
            const auto   byte = static_cast<uint8_t>(text[i]);
            if (node->count > 8) child = std::lower_bound(child, end, byte, [](const Node & n, uint8_t b) { return n.byte < b; });
            else while (child < end && child->byte < byte) ++child;
            if (child == end || child->byte != byte) return;
            node = child;
            if (node->id >= 0) f(i + 1, node->id);
        }
    }

private:
    struct Node {
        uint32_t children = 0; // index of the first
        int32_t  id       = -1;
        uint16_t count    = 0;
        uint8_t  byte     = 0;
    };
    std::vector<Node> nodes_;
};

class Unigram final : public Model {
public:
    explicit Unigram(const json & config) {
        const auto & list = config.at("vocab");
        vocab.reserve(list.size());
        double lowest = std::numeric_limits<double>::infinity();
        for (const auto & entry : list) {
            const auto & token = entry.at(0).get_ref<const std::string &>();
            vocab.add(token, static_cast<int64_t>(scores_.size()));
            scores_.push_back(entry.at(1).get<double>());
            lowest = std::min(lowest, scores_.back());
        }
        trie_          = std::make_unique<Trie>(vocab);
        unk_score_     = lowest - 10;
        byte_fallback_ = config.value("byte_fallback", false);
        unk_           = config.contains("unk_id") && config["unk_id"].is_number() ? config["unk_id"].get<int64_t>() : -1;
    }

    // The most probable segmentation (Viterbi).
    void tokenize(std::string_view word, std::vector<Token> & out) const override {
        struct Node {
            double  score = -std::numeric_limits<double>::infinity();
            size_t  start = 0;
            int64_t id    = -1;
        };
        std::vector<Node> best(word.size() + 1);
        best[0].score = 0;
        for (size_t at = 0; at < word.size(); at += unicode::length(word[at])) {
            const size_t one    = unicode::length(word[at]);
            bool         single = false;
            const auto   offer  = [&](size_t end, double score, int64_t id) {
                if (best[at].score + score > best[end].score) best[end] = { best[at].score + score, at, id };
            };
            trie_->prefixes(word.substr(at), [&](size_t n, int64_t id) {
                single |= n == one;
                offer(at + n, scores_[static_cast<size_t>(id)], id == unk_ ? -1 : id);
            });
            if (!single) offer(at + one, unk_score_, -1);
        }

        const size_t before = out.size();
        for (size_t end = word.size(); end > 0; end = best[end].start) {
            const Node & node = best[end];
            // Neighbouring unknown characters become one unknown token.
            if (node.id < 0 && out.size() > before && out.back().id < 0) out.back().start = node.start;
            else out.push_back({ node.id, node.start, end });
        }
        std::reverse(out.begin() + static_cast<std::ptrdiff_t>(before), out.end());
        if (std::none_of(out.begin() + static_cast<std::ptrdiff_t>(before), out.end(), [](const Token & t) { return t.id < 0; })) return;

        const std::vector<Token> tokens(out.begin() + static_cast<std::ptrdiff_t>(before), out.end());
        out.resize(before, {});
        for (const Token & t : tokens) {
            if (t.id >= 0) {
                out.push_back(t);
                continue;
            }
            const size_t first = out.size();
            if (byte_fallback_ && append_bytes(word, t.start, t.end, out)) {
                for (size_t i = first; i < out.size(); ++i) out[i].start = t.start, out[i].end = t.end;
                continue;
            }
            if (unk_ < 0) throw Error("the tokenizer has no token for '" + std::string(word.substr(t.start, t.end - t.start)) + "'");
            out.push_back({ unk_, t.start, t.end, true });
        }
    }

private:
    std::unique_ptr<Trie> trie_;
    std::vector<double>   scores_;
    double                unk_score_;
    int64_t               unk_;
    bool                  byte_fallback_;
};

} // namespace

TFCPP_REGISTER(unigram) {
    registry.add_model("Unigram", [](const json & config) -> std::unique_ptr<Model> { return std::make_unique<Unigram>(config); });
}

} // namespace transformers::tokenizer
