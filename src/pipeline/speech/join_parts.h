#pragma once

#include "transcript.h"

namespace transformers::speech {

// What the model wrote for a part of the audio
struct Part {
    std::vector<SpeechSeq2SeqModel::Token> tokens;
    double                                 length = 0, left = 0, right = 0; // in seconds; the stride is what it shares with the part before and after it
};

struct Segment {
    Chunk              chunk;
    std::vector<Chunk> words; // only when wanted
};

// Joins the parts, and removes what overlapping ones have twice. `spaces`: see words_of(). This is _decode_asr() of
// transformers.
std::vector<Segment> join_parts(const Tokenizer & tokenizer, const std::vector<Part> & parts, bool words, bool spaces);

} // namespace transformers::speech
