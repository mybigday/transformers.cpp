#include "transducer.h"

#include "utils/tensor_conversion.h"

namespace transformers {

Transducer load_transducer(ModelContext & context, int encoder_threads) {
    // The decoder and the joint graph compute one small vector for each token or frame. Waking other threads up takes
    // longer than that, and they would take the processor from the encoder while they wait for more work.
    SessionOptions small   = context.options().session;
    small.intra_op_threads = 1;
    SessionOptions encoder = context.options().session;
    if (encoder.intra_op_threads == 0) encoder.intra_op_threads = encoder_threads;
    return { context.model({ { "encoder", "encoder_model" } }, encoder), context.model({ { "decoder", "decoder_model" }, { "joint", "joint_model" } }, small) };
}

ValuePtr row_of(const Tensor & from, size_t row, size_t rank) {
    Shape shape(rank, 1);
    shape.back() = from.shape().back();
    return make_value(view(from, shape, row * static_cast<size_t>(shape.back())));
}

} // namespace transformers
