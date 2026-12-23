#include "kernels.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <math.h>

#if defined(TFCPP_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace transformers::math {

#ifdef TFCPP_AVX2
static bool has_avx2() {
#ifdef _MSC_VER
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const int need = 1 << 12 | 1 << 27 | 1 << 28; // FMA, OSXSAVE, AVX
    if ((r[2] & need) != need || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return r[1] & 1 << 5;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

const std::vector<const Kernels *> & available_kernels() {
    static const std::vector<const Kernels *> kernels = [] {
        std::vector<const Kernels *> out;
#ifdef TFCPP_AVX2
        if (has_avx2()) out.push_back(&kAvx2);
#endif
        out.push_back(&kBaseline);
        return out;
    }();
    return kernels;
}

} // namespace transformers::math

// For the instruction set that the build targets: SSE2, NEON, or SIMD of WebAssembly.
#include "kernels.h"

#include <cstdint>
#include <cstring>

#define LANES 4
#define KERNELS kBaseline
#define KERNELS_NAME "baseline"
#include "kernels.inc"
