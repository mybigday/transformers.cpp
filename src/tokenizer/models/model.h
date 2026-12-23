#pragma once

#include "tokenizer/tokenizer_json.h"
#include "tokenizer/models/vocabulary.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace transformers::tokenizer {

struct Token {
    int64_t id;
    size_t  start, end;      // in the word
    bool    literal = false; // its text is that part of the word, not what the vocabulary has for the id
};

// Turns the pieces into tokens.
class Model {
public:
    virtual ~Model()                                                               = default;
    virtual void tokenize(std::string_view word, std::vector<Token> & out) const = 0; // appends; `word` is not empty

    Vocabulary vocab;

protected:
    void    read_vocab(const json & config);       // where it is an object
    int64_t unknown_id(const json & config) const; // of `unk_token`; -1: none

    // Appends "<0xNN>" for each byte; nothing when the vocabulary lacks one.
    bool append_bytes(std::string_view word, size_t start, size_t end, std::vector<Token> & out) const;
};

// The `type` of a model. Old files do not have it.
std::string model_type(const json & config);

} // namespace transformers::tokenizer
