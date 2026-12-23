#pragma once

#include "math/kernels.h"

#include <cstddef>
#include <vector>

namespace transformers::math {

// Audio with another number of samples per second, without what cannot be heard at the new rate: a windowed sinc with the
// numbers of "kaiser_best" of resampy and torchaudio.
std::vector<float> resample_audio(const float * in, size_t size, int from, int to, const Kernels & kernels = *available_kernels().front());

} // namespace transformers::math
