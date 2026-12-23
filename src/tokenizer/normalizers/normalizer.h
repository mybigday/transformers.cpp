#pragma once

#include "tokenizer/aligned_text.h"
#include "tokenizer/tokenizer_json.h"

#include <functional>

namespace transformers::tokenizer {

// Changes a text before it is split.
using Normalizer = std::function<void(AlignedText & text)>;

// The `pattern` of Replace, and of the pre-tokenizer Split. In replace.cpp.
unicode::Regex make_pattern(const json & pattern);

// Applies NFD. In unicode.cpp.
void decompose(AlignedText & text);

} // namespace transformers::tokenizer
