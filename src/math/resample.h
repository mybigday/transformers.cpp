#pragma once

#include "math/kernels.h"

#include <cstddef>
#include <cstdint>

namespace transformers::math {

enum class Filter { nearest = 0, lanczos = 1, bilinear = 2, bicubic = 3, box = 4, hamming = 5 }; // numbered as in Pillow, and so in configs

// Makes an image of another size, `channels` bytes for each pixel, exactly as Pillow does. When it becomes smaller, all
// of its pixels count.
void resize(const uint8_t * in, size_t width, size_t height, size_t channels, uint8_t * out, size_t out_width, size_t out_height, Filter filter,
            const Kernels & kernels = *available_kernels().front());

// Makes a map of another size, as torch.nn.functional.interpolate does with align_corners=False: each number is made of
// the 4, or for `cubic` the 16, that are next to it.
void interpolate(const float * in, size_t width, size_t height, float * out, size_t out_width, size_t out_height, bool cubic = false,
                 const Kernels & kernels = *available_kernels().front());

// Makes a map of another size, as scikit-image does: it is blurred as much as it becomes smaller, and then interpolated.
void resize_smooth(const float * in, size_t width, size_t height, float * out, size_t out_width, size_t out_height, const Kernels & kernels = *available_kernels().front());

} // namespace transformers::math
