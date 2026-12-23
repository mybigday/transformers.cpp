#pragma once

#include "transformers/tokenizer.h"

#include <map>
#include <string>
#include <vector>

namespace transformers::tokenizer {

std::string render_chat(const Tokenizer::ChatTemplates & templates, const std::string & messages, const ChatOptions & options,
                        const std::map<std::string, std::string> & special_tokens);

// The texts that the template itself writes: what is outside of its statements, and the strings in them.
std::vector<std::string> literals_of(const std::string & chat_template);

} // namespace transformers::tokenizer
