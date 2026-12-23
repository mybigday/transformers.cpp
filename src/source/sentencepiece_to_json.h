#pragma once

#include "transformers/source.h"

#include <string>

namespace transformers {

// The tokenizer.json of a SentencePiece model, as `transformers` converts it. Only for those of the type BPE that take text as
// it is, such as those of Gemma.
std::string sentencepiece_to_json(const Blob & model);

} // namespace transformers
