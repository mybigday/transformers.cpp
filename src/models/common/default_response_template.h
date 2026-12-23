#pragma once

#include "transformers/model.h"

#include <string>

namespace transformers {

// How to read the answers of models whose tokenizer_config.json does not say it (response_parser.h). Empty when not known.
std::string default_response_template(const ModelContext & context);

} // namespace transformers
