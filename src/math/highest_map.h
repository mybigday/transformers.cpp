#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformers::math {

// Which of many maps is the highest one at each pixel. The maps are given one after another, so that not all of them have
// to be in memory; the first of equal ones counts.
class HighestMap {
public:
    explicit HighestMap(size_t pixels) : best_(pixels), owner_(pixels) {}

    void add(const float * map); // the next one

    const std::vector<int32_t> & owner() const { return owner_; } // the number of the map, from 0

private:
    std::vector<float>   best_;
    std::vector<int32_t> owner_;
    int32_t              count_ = 0;
};

} // namespace transformers::math
