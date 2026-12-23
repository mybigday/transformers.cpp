#include "pipeline/common/multimodal_generator.h"

namespace transformers {

TFCPP_REGISTER(any_to_any) { add_multimodal_generator<AnyToAny>(registry); }

} // namespace transformers
