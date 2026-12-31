#pragma once

#include <cstddef>
#include <vector>

namespace transformers::math {

// The probabilities of `count` choices, which are `stride` numbers apart. They are 0 for -infinity.
std::vector<float> softmax(const float * logits, size_t count, size_t stride = 1);

// The logarithms of the probabilities, in place, with the fastest kernels. `blocks` is memory to use again.
void log_softmax(float * logits, size_t count, std::vector<double> & blocks);

float sigmoid(float x);

// Of the labels of a classifier: sigmoids when several can be right, or when there is only one, for which a softmax is
// always 1.
std::vector<float> probabilities(const float * logits, size_t count, bool multi_label);

// The indices of the `k` largest numbers, the largest first, and the first of equal ones. 0: all.
std::vector<size_t> top_k(const std::vector<float> & x, size_t k);

} // namespace transformers::math
