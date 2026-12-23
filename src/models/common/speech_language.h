#pragma once

#include <string>

namespace transformers {

// The code that speech models have for a language: from the code, the English name, or the token such as "<|en|>".
// Throws when there is none.
std::string speech_language(const std::string & language);

// Whether the language, which is a code, is written with spaces. When it is empty, `text` tells.
bool has_spaces(const std::string & language, const std::string & text);

bool is_chinese(char32_t c);

} // namespace transformers
