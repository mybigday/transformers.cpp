#include "math/resample.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace transformers::math {

namespace {

constexpr double kPi = 3.14159265358979323846;

double weight(Filter filter, double x) {
    x = std::abs(x);
    switch (filter) {
        case Filter::box: return x < 0.5 ? 1 : 0; // see weights_of() for 0.5 itself
        case Filter::bilinear: return x < 1 ? 1 - x : 0;
        case Filter::hamming: return x == 0 ? 1 : x >= 1 ? 0 : std::sin(x * kPi) / (x * kPi) * (0.54 + 0.46 * std::cos(x * kPi));
        case Filter::bicubic: return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0;
        case Filter::lanczos: {
            const auto sinc = [](double v) { return v == 0 ? 1 : std::sin(v * kPi) / (v * kPi); };
            return x < 3 ? sinc(x) * sinc(x / 3) : 0;
        }
        case Filter::nearest: break;
    }
    return 0;
}

double support(Filter filter) {
    switch (filter) {
        case Filter::box: return 0.5;
        case Filter::bicubic: return 2;
        case Filter::lanczos: return 3;
        default: return 1;
    }
}

// What each position along one axis is made of: `count` positions from `first` on.
template <class T> struct Weights {
    size_t              count = 0;
    std::vector<size_t> first;
    std::vector<T>      values; // [positions, count]
};

Weights<int32_t> weights_of(Filter filter, size_t in, size_t out) {
    const double     scale = static_cast<double>(in) / static_cast<double>(out), wide = std::max(scale, 1.0), reach = support(filter) * wide;
    Weights<int32_t> w;
    w.count = std::min(in, static_cast<size_t>(std::ceil(reach)) * 2 + 1);
    w.first.resize(out);
    w.values.resize(out * w.count);
    std::vector<double> row(w.count);
    for (size_t i = 0; i < out; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        const auto   first  = static_cast<size_t>(std::max(0.0, std::trunc(center - reach + 0.5)));
        const auto   last   = std::min(in, static_cast<size_t>(center + reach + 0.5));
        double       sum    = 0;
        for (size_t k = 0; k < w.count; ++k) {
            const double x = (static_cast<double>(first + k) - center + 0.5) / wide;
            row[k]         = first + k >= last ? 0 : filter == Filter::box ? (x > -0.5 && x <= 0.5) : weight(filter, x);
            sum += row[k];
        }
        // The row must not end after the input, so it can begin earlier than it needs to.
        const size_t moved = first + w.count > in ? first + w.count - in : 0;
        w.first[i]         = first - moved;
        for (size_t k = 0; k + moved < w.count; ++k) {
            const double v                    = sum != 0 ? row[k] / sum : row[k];
            w.values[i * w.count + k + moved] = static_cast<int32_t>((v < 0 ? -0.5 : 0.5) + v * (1 << 22));
        }
    }
    return w;
}

Weights<float> neighbours(size_t in, size_t out, bool cubic) {
    const double   scale = static_cast<double>(in) / static_cast<double>(out);
    const auto     last  = static_cast<std::ptrdiff_t>(in) - 1;
    const size_t   reach = cubic ? 4 : 2;
    Weights<float> w;
    w.count = std::min(in, reach);
    w.first.resize(out);
    w.values.resize(out * w.count);
    for (size_t i = 0; i < out; ++i) {
        const double at    = (static_cast<double>(i) + 0.5) * scale - 0.5;
        const auto   left  = static_cast<std::ptrdiff_t>(std::floor(at)) - (cubic ? 1 : 0);
        const auto   first = std::clamp<std::ptrdiff_t>(left, 0, static_cast<std::ptrdiff_t>(in - w.count));
        w.first[i]         = static_cast<size_t>(first);
        for (size_t k = 0; k < reach; ++k) {
            const double x = std::abs(at - static_cast<double>(left + static_cast<std::ptrdiff_t>(k)));
            constexpr double a = -0.75;
            const double v = !cubic ? 1 - x : x <= 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : ((x - 5) * x + 8) * x * a - 4 * a;
            // The numbers at the edge go on outside.
            const auto from = std::clamp<std::ptrdiff_t>(left + static_cast<std::ptrdiff_t>(k), 0, last);
            w.values[i * w.count + static_cast<size_t>(from - first)] += static_cast<float>(v);
        }
    }
    return w;
}

// A Gaussian blur and then linear interpolation. The map goes on mirrored at its edges.
Weights<float> blurred_neighbours(size_t in, size_t out) {
    const double        scale = static_cast<double>(in) / static_cast<double>(out), sigma = std::max(0.0, (scale - 1) / 2);
    const auto          reach = static_cast<std::ptrdiff_t>(4 * sigma + 0.5), size = static_cast<std::ptrdiff_t>(in);
    std::vector<double> blur;
    double              sum = 0;
    for (std::ptrdiff_t x = -reach; x <= reach; ++x) {
        blur.push_back(x == 0 ? 1 : std::exp(-0.5 * static_cast<double>(x * x) / (sigma * sigma)));
        sum += blur.back();
    }
    Weights<float> w;
    w.count = std::min(in, static_cast<size_t>(2 * reach + 2));
    w.first.resize(out);
    w.values.resize(out * w.count);
    for (size_t i = 0; i < out; ++i) {
        const double at    = (static_cast<double>(i) + 0.5) * scale - 0.5;
        const auto   left  = static_cast<std::ptrdiff_t>(std::floor(at));
        const double right = at - static_cast<double>(left);
        const auto   first = std::clamp<std::ptrdiff_t>(left - reach, 0, size - static_cast<std::ptrdiff_t>(w.count));
        w.first[i]         = static_cast<size_t>(first);
        for (std::ptrdiff_t x = -reach; x <= reach + 1; ++x) {
            double value = 0;
            if (x <= reach) value += blur[static_cast<size_t>(x + reach)] * (1 - right);
            if (x > -reach) value += blur[static_cast<size_t>(x + reach - 1)] * right;
            std::ptrdiff_t from = left + x;
            while (size > 1 && (from < 0 || from >= size)) from = from < 0 ? -from : 2 * (size - 1) - from;
            if (size == 1) from = 0;
            w.values[i * w.count + static_cast<size_t>(from - first)] += static_cast<float>(value / sum);
        }
    }
    return w;
}

// Along the rows. A strip of some rows is turned by 90 degrees first, so that the pixels of all of them that belong to one
// column are next to each other.
template <class T, class W, class Blend>
void turn_and_blend(const T * in, size_t width, size_t height, size_t pixel, T * out, size_t out_width, const Weights<W> & w, Blend blend) {
    constexpr size_t kRows = 16;
    std::vector<T>   strip(width * kRows * pixel), turned(kRows * pixel);
    for (size_t y = 0; y < height; y += kRows) {
        const size_t rows = std::min(kRows, height - y), line = kRows * pixel;
        for (size_t r = 0; r < rows; ++r) {
            const T * from = in + (y + r) * width * pixel;
            T *       to   = strip.data() + r * pixel;
            for (size_t x = 0; x < width; ++x) std::copy_n(from + x * pixel, pixel, to + x * line);
        }
        for (size_t x = 0; x < out_width; ++x) {
            blend(strip.data() + w.first[x] * line, line, w.values.data() + x * w.count, w.count, line, turned.data());
            for (size_t r = 0; r < rows; ++r) std::copy_n(turned.data() + r * pixel, pixel, out + ((y + r) * out_width + x) * pixel);
        }
    }
}

// across(in, height, out) makes the rows narrower or wider; blend() makes a row of some rows.
template <class T, class W, class Across, class Blend>
void resample(const T * in, size_t width, size_t height, size_t pixel, T * out, size_t out_width, size_t out_height, const Weights<W> & rows, Across across, Blend blend) {
    std::vector<T> narrow;
    const size_t   line = out_width * pixel;
    if (width != out_width) {
        // Only the rows that the second step reads
        const size_t top = height == out_height ? 0 : *std::min_element(rows.first.begin(), rows.first.end());
        T *          to  = out;
        if (height != out_height) {
            narrow.resize(height * line);
            to = narrow.data();
        }
        const size_t bottom = height == out_height ? height : *std::max_element(rows.first.begin(), rows.first.end()) + rows.count;
        across(in + top * width * pixel, bottom - top, to + top * line);
        in = to;
    }
    if (height == out_height) {
        if (in != out) std::copy_n(in, height * line, out);
        return;
    }
    for (size_t y = 0; y < out_height; ++y) blend(in + rows.first[y] * line, line, rows.values.data() + y * rows.count, rows.count, line, out + y * line);
}

void resize_floats(const float * in, size_t width, size_t height, float * out, size_t out_width, size_t out_height, const Weights<float> & columns, const Weights<float> & rows, const Kernels & kernels) {
    const auto across = [&](const float * from, size_t n, float * to) { turn_and_blend(from, width, n, 1, to, out_width, columns, kernels.blend_floats); };
    resample(in, width, height, 1, out, out_width, out_height, rows, across, kernels.blend_floats);
}

} // namespace

void resize(const uint8_t * in, size_t width, size_t height, size_t channels, uint8_t * out, size_t out_width, size_t out_height, Filter filter, const Kernels & kernels) {
    if (filter == Filter::nearest) {
        const double        sx = static_cast<double>(width) / static_cast<double>(out_width), sy = static_cast<double>(height) / static_cast<double>(out_height);
        std::vector<size_t> columns(out_width);
        double              at = sx * 0.5; // adds up as in Pillow, so that rounding is the same
        for (auto & c : columns) c = std::min(width - 1, static_cast<size_t>(at)), at += sx;
        at = sy * 0.5;
        for (size_t y = 0; y < out_height; ++y, at += sy) {
            const uint8_t * row = in + std::min(height - 1, static_cast<size_t>(at)) * width * channels;
            for (const size_t c : columns) out = std::copy_n(row + c * channels, channels, out);
        }
        return;
    }
    const auto columns = weights_of(filter, width, out_width);
    const auto across  = [&](const uint8_t * from, size_t rows, uint8_t * to) {
        if (channels >= 3) kernels.blend_pixels(from, width * channels, rows, channels, columns.first.data(), columns.values.data(), columns.count, out_width, to, out_width * channels);
        else turn_and_blend(from, width, rows, channels, to, out_width, columns, kernels.blend_bytes);
    };
    resample(in, width, height, channels, out, out_width, out_height, weights_of(filter, height, out_height), across, kernels.blend_bytes);
}

void interpolate(const float * in, size_t width, size_t height, float * out, size_t out_width, size_t out_height, bool cubic, const Kernels & kernels) {
    resize_floats(in, width, height, out, out_width, out_height, neighbours(width, out_width, cubic), neighbours(height, out_height, cubic), kernels);
}

void resize_smooth(const float * in, size_t width, size_t height, float * out, size_t out_width, size_t out_height, const Kernels & kernels) {
    resize_floats(in, width, height, out, out_width, out_height, blurred_neighbours(width, out_width), blurred_neighbours(height, out_height), kernels);
}

} // namespace transformers::math
