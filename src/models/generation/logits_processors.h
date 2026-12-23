#pragma once

#include "transformers/generation.h"

namespace transformers::generation {

using Processors = std::vector<std::shared_ptr<LogitsProcessor>>;

// The processors that the options ask for, in the order of transformers, for one sequence. `max_length` is
// what it can have at most, with the prompt.
Processors make_processors(const GenerationOptions & options, const GenerationContext & context, size_t max_length);

} // namespace transformers::generation
