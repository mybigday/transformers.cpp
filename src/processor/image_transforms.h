#pragma once

#include "math/resample.h"
#include "transformers/processor.h"

// What image processors do with images, with the results of the image library of transformers (Pillow).
namespace transformers {

struct Size {
    int64_t width = 0, height = 0;
    bool    operator==(const Size & o) const { return width == o.width && height == o.height; }
    bool    operator!=(const Size & o) const { return !(*this == o); }
};

inline Size size_of(const Image & image) { return { image.width, image.height }; }

void  check(const Image & image); // throws when there are not as many pixels as its size says
Image make_image(Size size, int channels, uint8_t value = 0);
Image to_rgb(const Image & image);  // from grey, or without the alpha channel
Image to_grey(const Image & image);
Image resize(const Image & image, Size size, math::Filter filter);

// The part of an image that begins at x, y. What is outside of the image is 0.
Image crop(const Image & image, int64_t x, int64_t y, Size size);
Image center_crop(const Image & image, Size size);

// From planes with numbers from 0 to 1; those outside become 0 or 1. Rounds to the nearest byte, or down.
Image to_image(const float * planes, Size size, int channels, bool round);

Image rotate_right(const Image & image);

} // namespace transformers
