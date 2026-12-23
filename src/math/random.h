#pragma once

#include <cstddef>
#include <cstdint>

namespace transformers::math {

// xoshiro256++. The numbers of a seed are the same on every platform, unlike those of the distributions of
// the standard library.
class Random {
public:
    Random(uint64_t seed, uint64_t stream);
    uint64_t next();
    double   uniform() { return static_cast<double>(next() >> 11) * 0x1p-53; } // 0 <= u < 1
    void     normal(float * out, size_t n);                                        // of a normal distribution with the mean 0 and the variance 1

private:
    uint64_t state_[4];
};

} // namespace transformers::math
