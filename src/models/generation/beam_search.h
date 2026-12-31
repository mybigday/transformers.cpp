#pragma once

#include "transformers/decoder.h"

namespace transformers::generation {

// How long a text can become, prompt included. Throws when the prompt is empty, or more than the model or the cache takes.
size_t length_limit(const Decoder & decoder, const Cache & cache, const std::vector<int64_t> & prompt, const GenerationOptions & options);

// The most likely text by the beam search of transformers.
Generated beam_search(const Decoder & decoder, const std::vector<int64_t> & prompt, const GenerationOptions & options, Cache & cache, const ValueMap & context,
                      const std::shared_ptr<const Tokenizer> & tokenizer);

} // namespace transformers::generation
