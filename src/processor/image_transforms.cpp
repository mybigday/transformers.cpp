#include "processor/image_transforms.h"

#include "transformers/error.h"

#include <algorithm>

namespace transformers {

namespace {

size_t row_bytes(const Image & image) { return static_cast<size_t>(image.width) * static_cast<size_t>(image.channels); }

} // namespace

void check(const Image & image) {
    const bool good = image.width > 0 && image.height > 0 && (image.channels == 1 || image.channels == 3 || image.channels == 4);
    if (!good || image.pixels.size() != static_cast<size_t>(image.height) * row_bytes(image)) throw Error("the image has no pixels, or not as many as its size says");
}

Image make_image(Size size, int channels, uint8_t value) {
    if (size.width <= 0 || size.height <= 0 || size.width > 100000 || size.height > 100000) throw Error("an image cannot have " + std::to_string(size.width) + " x " + std::to_string(size.height) + " pixels");
    Image out;
    out.width    = static_cast<int>(size.width);
    out.height   = static_cast<int>(size.height);
    out.channels = channels;
    out.pixels.assign(static_cast<size_t>(size.width) * static_cast<size_t>(size.height) * static_cast<size_t>(channels), value);
    return out;
}

Image to_rgb(const Image & image) {
    if (image.channels == 3) return image;
    Image        out   = make_image(size_of(image), 3);
    const size_t count = out.pixels.size() / 3, from = static_cast<size_t>(image.channels);
    for (size_t i = 0; i < count; ++i) {
        for (size_t c = 0; c < 3; ++c) out.pixels[i * 3 + c] = image.pixels[i * from + (from > 2 ? c : 0)];
    }
    return out;
}

Image to_grey(const Image & image) {
    if (image.channels == 1) return image;
    const Image rgb = to_rgb(image);
    Image       out = make_image(size_of(image), 1);
    for (size_t i = 0; i < out.pixels.size(); ++i) {
        const uint8_t * p = rgb.pixels.data() + i * 3;
        out.pixels[i]     = static_cast<uint8_t>((p[0] * 19595u + p[1] * 38470u + p[2] * 7471u + 0x8000u) >> 16);
    }
    return out;
}

Image resize(const Image & image, Size size, math::Filter filter) {
    if (size == size_of(image)) return image;
    Image out = make_image(size, image.channels);
    math::resize(image.pixels.data(), static_cast<size_t>(image.width), static_cast<size_t>(image.height), static_cast<size_t>(image.channels), out.pixels.data(), static_cast<size_t>(size.width),
                 static_cast<size_t>(size.height), filter);
    return out;
}

Image crop(const Image & image, int64_t x, int64_t y, Size size) {
    Image      out      = make_image(size, image.channels);
    const auto channels = static_cast<size_t>(image.channels);
    const int64_t left = std::max<int64_t>(x, 0), right = std::min<int64_t>(x + size.width, image.width);
    for (int64_t row = std::max<int64_t>(y, 0); left < right && row < std::min<int64_t>(y + size.height, image.height); ++row) {
        const auto from = image.pixels.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(row) * row_bytes(image) + static_cast<size_t>(left) * channels);
        std::copy(from, from + static_cast<std::ptrdiff_t>(static_cast<size_t>(right - left) * channels),
                  out.pixels.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(row - y) * row_bytes(out) + static_cast<size_t>(left - x) * channels));
    }
    return out;
}

Image center_crop(const Image & image, Size size) {
    // Rounds down, also for a border around a smaller image, which transformers makes 0
    const auto begin = [](int64_t have, int64_t want) { return have >= want ? (have - want) / 2 : -((want - have + 1) / 2) ; };
    return crop(image, begin(image.width, size.width), begin(image.height, size.height), size);
}

Image to_image(const float * planes, Size size, int channels, bool round) {
    Image        out  = make_image(size, channels);
    const auto   step = static_cast<size_t>(channels);
    const size_t n    = out.pixels.size() / step;
    for (size_t c = 0; c < step; ++c) {
        const float * x  = planes + c * n;
        uint8_t *     to = out.pixels.data() + c;
        for (size_t i = 0; i < n; ++i) to[i * step] = static_cast<uint8_t>(std::min(std::max(x[i], 0.0f), 1.0f) * 255 + (round ? 0.5f : 0.0f));
    }
    return out;
}

Image rotate_right(const Image & image) {
    Image      out      = make_image({ image.height, image.width }, image.channels);
    const auto w = static_cast<size_t>(image.width), h = static_cast<size_t>(image.height), channels = static_cast<size_t>(image.channels);
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) std::copy_n(image.pixels.data() + (y * w + x) * channels, channels, out.pixels.data() + (x * h + h - 1 - y) * channels);
    }
    return out;
}

} // namespace transformers
