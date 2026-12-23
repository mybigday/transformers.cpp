#pragma once

#include "transformers/generation.h"

#include <optional>
#include <string>

/// @file
/// Structured output: the model can only write text of a given format. Link transformers::grammar.
///
/// ```cpp
/// TextGeneration::Options options;
/// options.logits_processors = { json_schema(R"({"type": "object", "properties": {"age": {"type": "integer"}}})") };
/// ```
///
/// The model does not know about the format, so tell it in the prompt too. The text can still end early, by
/// FinishReason::length.
///
/// The first use with a model prepares its vocabulary and the format. Keep the result of these functions, or
/// give them the same text again, and later uses are fast. They can be used by many threads at the same time.
namespace transformers {

struct JsonOptions {
    /// Whitespace between the parts of the JSON is up to the model, but at most this many characters at a time,
    /// since small models can go on with it forever. More takes longer to prepare. 0: always written like {"a": 1, "b": [2, 3]}
    size_t max_whitespace = 20;

    /// Objects can have properties, and arrays items, that the schema does not mention. False is stricter than
    /// JSON Schema; a schema can still allow them with additionalProperties.
    bool additional = false;

    /// Properties can come in any order. Otherwise they come in the order of the schema.
    bool any_order = false;

    /// Goes on when a part of the schema cannot be enforced, such as "uniqueItems". Otherwise that is an Error.
    bool ignore_unsupported = false;
};

LogitsProcessorFactory json_schema(std::string schema, JsonOptions options = {});
LogitsProcessorFactory json_object(size_t max_whitespace = 20); ///< any JSON object

/// A regular expression, with the syntax of JavaScript, for the whole text.
LogitsProcessorFactory regex(std::string pattern);

/// A context-free grammar like the GBNF of llama.cpp:
/// ```cpp
/// root ::= "yes" | "no" (" because " [a-z ]+)?
/// ```
LogitsProcessorFactory grammar(std::string ebnf, std::string root = "root");

/// A grammar of Lark. It begins at the rule `start`.
LogitsProcessorFactory lark_grammar(std::string text);

/// Free text with parts of a given format, such as tool calls: a "structural tag" of XGrammar, in JSON.
/// https://xgrammar.mlc.ai/docs/structural_tag/structural_tag_overview.html
LogitsProcessorFactory structural_tag(std::string json);

} // namespace transformers
