#pragma once

#include "tokenizer/processors/processor.h"
#include "transformers/tokenizer.h"

#include <functional>
#include <optional>
#include <string_view>

namespace transformers::tokenizer {

// Shortens the texts to `room` tokens in total. `side` is where tokens are removed.
void truncate(Encoding & text, Encoding * pair, size_t room, const Truncation & truncation, Side side, bool overflowing);

// What was given to encode, which the offsets are of: the text or the pair, or a word of them.
using Source = std::function<std::string_view(int32_t sequence, int32_t word)>;

// Puts the special tokens around the texts, and joins them.
Encoding post_process(const PostProcessor & processor, Encoding text, std::optional<Encoding> pair, bool add_special_tokens, const Source & source);

} // namespace transformers::tokenizer
