#pragma once

#include "tokenizer/tokenizer_json.h"

#include <cstdint>
#include <vector>

namespace transformers::tokenizer {

// What a post-processor puts around the texts.
struct PostProcessor {
    // One of the texts, or special tokens.
    struct Part {
        int                      sequence = -1; // 0: the text, 1: the pair, -1: `ids`
        int64_t                  type_id  = 0;
        std::vector<int64_t>     ids      = {};
        std::vector<std::string> tokens   = {};
    };
    std::vector<Part> single{ { 0, 0 } };
    std::vector<Part> pair{ { 0, 0 }, { 1, 1 } };

    // Leaves the spaces at both ends of tokens out of their offsets.
    struct Trim {
        bool add_prefix_space; // whether one space before the text was added
    };
    std::vector<Trim> trims;

    static Part special(const json & token, int64_t type_id) { // ["[CLS]", 101]
        return { -1, type_id, { token.at(1).get<int64_t>() }, { token.at(0).get<std::string>() } };
    }
};

} // namespace transformers::tokenizer
