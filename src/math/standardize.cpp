#include "standardize.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace transformers::math {

void standardize_columns(float * x, size_t rows, size_t columns, double to_variance, double to_deviation) {
    if (rows == 0) return;
    std::vector<double> sums(columns), squares(columns);
    std::vector<float>  mean(columns), factor(columns);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < columns; ++c) sums[c] += static_cast<double>(x[r * columns + c]);
    }
    for (size_t c = 0; c < columns; ++c) mean[c] = static_cast<float>(sums[c] / static_cast<double>(rows));
    for (size_t r = 0; r < rows; ++r) {
        float * row = x + r * columns;
        for (size_t c = 0; c < columns; ++c) row[c] -= mean[c];
        for (size_t c = 0; c < columns; ++c) squares[c] += static_cast<double>(row[c] * row[c]);
    }
    const double divisor = rows > 1 ? static_cast<double>(rows - 1) : 1;
    for (size_t c = 0; c < columns; ++c) factor[c] = static_cast<float>(1 / (std::sqrt(squares[c] / divisor + to_variance) + to_deviation));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < columns; ++c) x[r * columns + c] *= factor[c];
    }
}

void standardize(const float * x, size_t n, double to_variance, float * out, const Kernels & kernels) {
    if (n == 0) return;
    double sum = 0, squares = 0;
    kernels.moments(x, n, &sum, &squares);
    const double mean = sum / static_cast<double>(n), variance = std::max(0.0, squares / static_cast<double>(n) - mean * mean);
    kernels.emphasize(x, n, static_cast<float>(mean), static_cast<float>(1 / std::sqrt(variance + to_variance)), 0, 0, out);
}

} // namespace transformers::math
