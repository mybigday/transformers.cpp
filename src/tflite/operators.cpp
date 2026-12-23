#include "tflite/operators.h"

#include "tflite/schema.h"
#include "utils/string.h"

namespace transformers::tflite {

std::vector<std::string> custom_operators(const Blob & blob) {
    const Buffer             buffer = bytes_of(blob);
    const Table              model  = Table::root(buffer);
    const Vector             codes  = model.vector(kOperatorCodes);
    std::vector<std::string> out;
    for (uint32_t i = 0; i < codes.count; ++i) {
        if (std::string name(model.element(codes, i).string(kCustomCode)); !name.empty()) out.push_back(std::move(name));
    }
    return out;
}

void refuse_tensorflow(const std::vector<std::string> & operators, const std::string & what) {
    for (const auto & op : operators) {
        if (starts_with(op, "Flex")) throw Error(what + ": it needs the operator " + op.substr(4) + " of TensorFlow, which LiteRT does not have. Convert the model again without \"select TF ops\"");
    }
}

} // namespace transformers::tflite
