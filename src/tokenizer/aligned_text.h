#pragma once

#include "utils/unicode.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace transformers::tokenizer {

struct Span {
    uint32_t start = 0;
    uint32_t end   = 0;
};

// Text that remembers which bytes of the input it came from, through all changes.
struct AlignedText {
    std::string       text;
    bool              tracked = false;
    std::vector<Span> spans;            // of each byte of `text`; empty when not tracked
    uint32_t          origin   = 0;     // where in the input it began
    bool              at_start = true;  // begins with the first character of the input
};

// Writes the new text of an AlignedText. Every normalizer and pre-tokenizer that changes text does it
// through this, so offsets are right without anything else to do.
class Rewriter {
public:
    static constexpr size_t kFront = static_cast<size_t>(-1); // before the first character

    explicit Rewriter(AlignedText & target) : target_(target), at_start_(target.at_start) {
        text_.reserve(target.text.size() + target.text.size() / 8 + 8);
        if (target.tracked) spans_.reserve(target.text.size() + target.text.size() / 8 + 8);
    }

    std::string_view source() const { return target_.text; }
    size_t           size() const { return text_.size(); }

    // Adds text that stands for the character at `at` in the old text.
    void add(std::string_view s, size_t at) {
        begin(at);
        text_ += s;
        if (target_.tracked) spans_.insert(spans_.end(), s.size(), at == kFront ? Span{ target_.origin, target_.origin } : target_.spans[at]);
    }
    void add(char32_t c, size_t at) {
        if (c < 0x80) {
            begin(at);
            text_.push_back(static_cast<char>(c));
            if (target_.tracked) spans_.push_back(at == kFront ? Span{ target_.origin, target_.origin } : target_.spans[at]);
        } else {
            char utf8[4];
            add(std::string_view(utf8, unicode::write(utf8, c)), at);
        }
    }

    // Keeps a part of the old text.
    void copy(size_t start, size_t end) {
        if (start == end) return;
        begin(start);
        text_.append(target_.text, start, end - start);
        if (target_.tracked) spans_.insert(spans_.end(), target_.spans.begin() + static_cast<std::ptrdiff_t>(start), target_.spans.begin() + static_cast<std::ptrdiff_t>(end));
    }

    // A changed character. `extra` is 1 if it was added, or minus how many of the old characters after
    // the one that it replaces are gone.
    struct Change {
        char32_t c;
        int      extra;
    };
    // Adds characters that replace what starts at `at` in the old text.
    void add(const std::vector<Change> & changes, size_t at);

    // Puts the new text in place of the old one.
    void finish() {
        target_.text     = std::move(text_);
        target_.spans    = std::move(spans_);
        target_.at_start = at_start_;
    }

private:
    void begin(size_t at) {
        if (text_.empty()) at_start_ = target_.at_start && (at == 0 || at == kFront);
    }

    AlignedText &     target_;
    std::string       text_;
    std::vector<Span> spans_;
    bool              at_start_;
};

} // namespace transformers::tokenizer
