#pragma once

#include <map>
#include <string>

namespace transformers {

// The dtype that the end of the name of a .tflite file stands for, as converters have words of their own: "8bits" is "q8". What is
// not known stays as it is.
inline std::string tflite_dtype(const std::string & name) {
    static const std::map<std::string, const char *> dtypes{
        { "", "fp32" }, { "f32", "fp32" }, { "float32", "fp32" }, { "f16", "fp16" }, { "float16", "fp16" }, { "8bits", "q8" }, { "quantized", "q8" }, { "dynamic", "q8" },
    };
    const auto it = dtypes.find(name);
    return it != dtypes.end() ? it->second : name;
}

} // namespace transformers
