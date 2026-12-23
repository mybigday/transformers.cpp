#pragma once

#include "kernels.h"

#include <cstddef>

namespace transformers::math {

// Each column of [rows][columns] gets the mean 0 and the variance 1, by the sample variance:
// x = (x - mean) / (sqrt(variance + to_variance) + to_deviation).
void standardize_columns(float * x, size_t rows, size_t columns, double to_variance, double to_deviation);

// The same for all numbers together, by their variance: out = (x - mean) / sqrt(variance + to_variance).
void standardize(const float * x, size_t n, double to_variance, float * out, const Kernels & kernels = *available_kernels().front());

} // namespace transformers::math
