#include "tokenizer/pre_tokenizers/splitting.h"

namespace transformers::tokenizer {

Behavior make_behavior(const std::string & name) {
    if (name == "Removed") return Behavior::removed;
    if (name == "Isolated") return Behavior::isolated;
    if (name == "MergedWithPrevious") return Behavior::merged_with_previous;
    if (name == "MergedWithNext") return Behavior::merged_with_next;
    if (name == "Contiguous") return Behavior::contiguous;
    throw Error("tokenizer.json has an unknown split behavior: " + name);
}

void split_at(const Range & piece, const std::vector<Range> & matches, bool invert, Behavior behavior, std::vector<Range> & out) {
    bool       previous = false; // whether the part before was a match
    size_t     parts = 0, pos = 0;
    const auto part = [&](size_t start, size_t end, bool match) {
        if (start == end) return;
        const bool any  = parts++ > 0;
        bool       join = false;
        switch (behavior) {
            case Behavior::removed:
            case Behavior::isolated: break;
            case Behavior::contiguous: join = any && previous == match; break;
            case Behavior::merged_with_previous: join = any && match && !previous; break;
            case Behavior::merged_with_next: join = any && previous && !match; break;
        }
        previous = match;
        if (behavior == Behavior::removed && match) return;
        if (join) out.back().end = piece.start + end;
        else out.push_back({ piece.start + start, piece.start + end });
    };
    for (const auto & m : matches) {
        if (m.start > pos) part(pos, m.start, invert);
        part(m.start, m.end, !invert);
        pos = m.end;
    }
    if (pos < piece.end - piece.start) part(pos, piece.end - piece.start, invert);
}

} // namespace transformers::tokenizer
