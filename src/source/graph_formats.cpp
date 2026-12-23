#include "source/graph_formats.h"

#include "transformers/error.h"
#include "utils/string.h"

namespace transformers {

std::set<std::string> formats_of(const std::vector<FileEntry> & files) {
    std::set<std::string> out;
    for (const auto & file : files) {
        for (const char * format : { "onnx", "tflite" }) {
            if (ends_with(file.name, std::string(".") + format)) out.insert(format);
        }
    }
    return out;
}

void check_formats(const ModelSource & source, const Backend & backend) {
    const auto        formats = formats_of(source.list());
    const std::string wanted  = backend.graph_extension();
    if (formats.empty() || formats.count(wanted.substr(1))) return;
    std::string others;
    for (const auto & format : formats) others += (others.empty() ? "." : ", .") + format;
    throw Error("the model has no graph for the backend '" + backend.name() + "', which loads " + wanted + " files; it has only " + others);
}

} // namespace transformers
