#include "math/highest_map.h"

#include <algorithm>

namespace transformers::math {

void HighestMap::add(const float * map) {
    const int32_t number = count_++;
    if (number == 0) {
        std::copy_n(map, best_.size(), best_.begin());
        return;
    }
    float *   best  = best_.data();
    int32_t * owner = owner_.data();
    for (size_t i = 0, n = best_.size(); i < n; ++i) {
        const bool higher = map[i] > best[i];
        best[i]           = higher ? map[i] : best[i];
        owner[i]          = higher ? number : owner[i];
    }
}

} // namespace transformers::math
