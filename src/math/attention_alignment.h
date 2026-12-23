#pragma once

#include "kernels.h"

#include <cstddef>
#include <vector>

namespace transformers::math {

// When each token was spoken, from the cross attention of the heads that follow the speech: `weights` are
// [heads][tokens][frames], and change. Returns the first frame of each token. This is what Whisper does for the
// timestamps of words: dynamic time warping over the attention, normalized and smoothed.
std::vector<size_t> align(float * weights, size_t heads, size_t tokens, size_t frames, size_t median_width = 7, const Kernels & kernels = *available_kernels().front());

} // namespace transformers::math
