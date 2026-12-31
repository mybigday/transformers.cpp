#include "math/softmax.h"

#include "math/kernels.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace transformers::math {

std::vector<float> softmax(const float * logits, size_t count, size_t stride) {
    std::vector<float> out(count);
    if (count == 0) return out;
    float high = logits[0];
    for (size_t i = 1; i < count; ++i) high = std::max(high, logits[i * stride]);
    double sum = 0;
    for (size_t i = 0; i < count; ++i) sum += out[i] = std::exp(logits[i * stride] - high);
    const auto by = static_cast<float>(1 / sum);
    for (float & x : out) x *= by;
    return out;
}

void log_softmax(float * x, size_t n, std::vector<double> & blocks) {
    const Kernels & kernels = *available_kernels().front();
    const float     high    = kernels.max(x, n);
    if (high == -std::numeric_limits<float>::infinity()) return;
    blocks.assign((n + kBlock - 1) / kBlock, 0);
    kernels.mass(x, n, high, blocks.data());
    double mass = 0;
    for (const double b : blocks) mass += b;
    const auto total = static_cast<float>(high + std::log(mass));
    for (size_t i = 0; i < n; ++i) x[i] -= total;
}

float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

std::vector<float> probabilities(const float * logits, size_t count, bool multi_label) {
    if (!multi_label && count != 1) return softmax(logits, count);
    std::vector<float> out(logits, logits + count);
    for (float & x : out) x = sigmoid(x);
    return out;
}

std::vector<size_t> top_k(const std::vector<float> & x, size_t k) {
    if (k == 0 || k > x.size()) k = x.size();
    std::vector<size_t> out(x.size());
    std::iota(out.begin(), out.end(), size_t(0));
    const auto end = out.begin() + static_cast<std::ptrdiff_t>(k);
    std::partial_sort(out.begin(), end, out.end(), [&](size_t a, size_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
    out.resize(k);
    return out;
}

} // namespace transformers::math
