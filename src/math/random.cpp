#include "random.h"

#include <cmath>

namespace transformers::math {

Random::Random(uint64_t seed, uint64_t stream) {
    // splitmix64, as the authors of xoshiro recommend. The first round keeps seeds and streams that are close apart.
    const auto mix = [](uint64_t & x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15u);
        z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z          = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return z ^ (z >> 31);
    };
    uint64_t x = mix(seed) ^ stream;
    for (auto & s : state_) s = mix(x);
}

uint64_t Random::next() {
    const auto     rotl = [](uint64_t x, int k) { return x << k | x >> (64 - k); };
    const uint64_t out = rotl(state_[0] + state_[3], 23) + state_[0], t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return out;
}

void Random::normal(float * out, size_t n) { // Box and Muller
    for (size_t i = 0; i < n; i += 2) {
        const double radius = std::sqrt(-2 * std::log(1 - uniform())), angle = 2 * 3.14159265358979323846 * uniform();
        out[i] = static_cast<float>(radius * std::cos(angle));
        if (i + 1 < n) out[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
}

} // namespace transformers::math
