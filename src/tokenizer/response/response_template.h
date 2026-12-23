#pragma once

#include "tokenizer/response/content_parsers.h"
#include "tokenizer/response/token_text.h"
#include "transformers/response_parser.h"
#include "utils/unicode.h"

#include <optional>
#include <string>
#include <vector>

namespace transformers::tokenizer {

// Where a field begins or ends.
struct Delimiter {
    unicode::Regex regex;
    bool           literal;           // one of some texts, and not a pattern
    bool           can_extend = false; // one of the texts is the beginning of another
};

struct Field {
    std::string              name;
    std::optional<Delimiter> open, close; // without `open` it has all text that belongs to no other field
    ContentParser            parse;
    bool                     streamed = true;  // its text is its value
    bool                     typed    = false; // its syntax tells strings from numbers
    bool                     by_tag   = false; // the model says of each value how to read it
    bool                     repeats  = false;
    std::optional<std::string> join; // makes one text of all matches
    bool                     optional = true;
    std::optional<Json>     transform;
    bool                     transform_each = false;

    // The value of the field. `captures` are the named groups of its delimiters.
    Json read(const std::string & text, const Json & captures) const;
};

class ParsedTemplate final : public ResponseTemplate {
public:
    ParsedTemplate(const Json & config, std::shared_ptr<const Tokenizer> tokenizer);

    // Without what is before the answer that `prompt` begins.
    std::string answer_of(const std::string & prompt) const;

    Json                            defaults = Json::object();
    std::vector<Field>               fields;
    std::optional<size_t>            rest; // the field without `open`
    std::shared_ptr<const Tokenizer> tokenizer;
    std::optional<ControlTokens>     control_tokens; // with a tokenizer

private:
    std::optional<Delimiter> start_;
};

} // namespace transformers::tokenizer
