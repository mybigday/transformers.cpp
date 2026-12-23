#pragma once

#include "nlohmann/json.hpp"
#include "transformers/error.h"
#include "utils/json.h"
#include "utils/string.h"

// The parts of a tokenizer.json. The directories and files are those of Hugging Face `tokenizers`:
// a directory for each stage, a file for each `type`. A type that serves two stages, such as
// ByteLevel, has one file, in the directory where the original has it.
//
// To add a type, write its file, with a TFCPP_REGISTER that adds it to the Registry (registry.h).
// Nothing else needs to change.
namespace transformers::tokenizer {

using json = nlohmann::json;

} // namespace transformers::tokenizer
