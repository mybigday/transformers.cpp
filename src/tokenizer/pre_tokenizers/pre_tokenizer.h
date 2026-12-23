#pragma once

#include "tokenizer/aligned_text.h"
#include "tokenizer/tokenizer_json.h"

#include <functional>
#include <vector>

namespace transformers::tokenizer {

using Range = unicode::Regex::Match;

// A text and the pieces that it is split into, in order. What is between the pieces is left out.
struct Pieces {
    AlignedText        text;
    std::vector<Range> ranges;

    std::string_view operator[](const Range & r) const { return std::string_view(text.text).substr(r.start, r.end - r.start); }

    // Whether a piece begins where the input does.
    bool is_first(const Range & r) const { return text.at_start && r.start == 0; }
};

// Splits the pieces further, or changes their text.
using PreTokenizer = std::function<void(Pieces & pieces)>;

} // namespace transformers::tokenizer
