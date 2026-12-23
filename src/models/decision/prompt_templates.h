#pragma once

#include "models/decision/common.h"

// For the models that have a `systemone` template as in llama.cpp, whose defaults follow those that its conversion scripts
// write (MIT, the ggml authors).
namespace transformers::decision {

// Between parts of a prompt that are encoded alone, and at the beginning of those that are shortened
constexpr char kSeparator[] = "<<decision:sep>>";
constexpr char kState[] = "<<decision:state>>", kInstructions[] = "<<decision:question>>", kOption[] = "<<decision:option>>";

// Of the model, or else the default
std::string template_of(const Tokenizer & tokenizer, const char * usual);

// `labels` can be empty.
std::string render(const Tokenizer & tokenizer, const std::string & source, const Json & state, const Question & question, const std::vector<std::string> & labels);

std::vector<std::string> split(const std::string & prompt);
Ids                      encode_parts(const Tokenizer & tokenizer, const std::string & prompt);

} // namespace transformers::decision
