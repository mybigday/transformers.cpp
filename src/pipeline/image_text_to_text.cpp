#include "pipeline/common/multimodal_generator.h"

namespace transformers {

TFCPP_REGISTER(image_text_to_text) {
    add_multimodal_generator<ImageTextToText>(registry);
    add_multimodal_generator<AudioTextToText>(registry);
}

} // namespace transformers
