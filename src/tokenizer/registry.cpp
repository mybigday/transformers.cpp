#include "tokenizer/registry.h"

namespace transformers::tokenizer {

void register_builtin(Registry & registry); // generated: calls each TFCPP_REGISTER

const Registry & Registry::builtin() {
    static const Registry registry = [] {
        Registry r;
        register_builtin(r);
        return r;
    }();
    return registry;
}

} // namespace transformers::tokenizer
