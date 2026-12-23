#include "kernels.h"

#ifdef TFCPP_AVX2

#include <cstdint>
#include <cstring>
#include <limits>
#include <math.h>

// After the headers, so that it is only for kernels.inc. For MSVC, CMakeLists.txt sets /arch:AVX2.
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC target("avx2,fma")
#endif

#define LANES 8
#define KERNELS kAvx2
#define KERNELS_NAME "avx2"
#include "kernels.inc"

#if defined(__clang__)
#pragma clang attribute pop
#endif

#endif
