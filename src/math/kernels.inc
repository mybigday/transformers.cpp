// Included by a source file that defines LANES, KERNELS and KERNELS_NAME. Functions here must be
// static, and must not use inline functions of other headers: the linker could pick the copy that
// was compiled for a newer CPU for the whole program.

namespace transformers::math {

namespace {

#include "kernels_audio.inc"
#include "kernels_logits.inc"
#include "kernels_image.inc"

} // namespace

const Kernels KERNELS = { KERNELS_NAME, W, mel, log, scale, emphasize, moments, median7, dot, argmax, max, divide, mass, moment, at_least, half_to_float, blend_bytes, blend_pixels, blend_floats };

} // namespace transformers::math
