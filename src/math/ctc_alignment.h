#pragma once

#include <cstddef>
#include <vector>

namespace transformers::math {

struct Span {
    size_t begin = 0, end = 0;
};

// The frames in which each label is spoken, by the most probable path of a CTC model that writes these labels.
// `scores` are the log-probabilities [frames][classes]; class 0 is the blank. Empty when there are too few frames.
std::vector<Span> ctc_align(const float * scores, size_t frames, size_t classes, const std::vector<size_t> & labels);

struct BoundaryOptions {
    double window       = 48;   // how far a boundary can move, in frames
    size_t min_duration = 6;    // of a word
    double penalty      = 0.05; // for each frame that it moves
};

// Moves the starts and ends of words, which take turns in `positions` (in frames), to where a model sees boundaries:
// `logits` are [frames][2], for a start and for an end. All are chosen together, so that the words follow each other.
// False, and nothing changes, when that is not possible.
bool refine_boundaries(std::vector<double> & positions, const float * logits, size_t frames, const BoundaryOptions & options);

// Where the quietest `window` samples begin, of those at multiples of it
size_t quietest(const float * samples, size_t count, size_t window);

} // namespace transformers::math
