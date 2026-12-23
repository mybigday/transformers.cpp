#include "source/select_dtypes.h"

#include "source/tflite_dtypes.h"
#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>

namespace transformers {

namespace {

// transformers.js DEFAULT_DTYPE_SUFFIX_MAPPING. fp32 has no suffix.
const std::pair<const char *, const char *> kDtypes[] = {
    { "q4f16", "_q4f16" }, { "q2f16", "_q2f16" }, { "q1f16", "_q1f16" }, { "fp16", "_fp16" },
    { "q8", "_quantized" }, { "int8", "_int8" },  { "uint8", "_uint8" }, { "bnb4", "_bnb4" },
    { "q4", "_q4" },        { "q2", "_q2" },      { "q1", "_q1" },
};

struct GraphName {
    std::string graph; // path without the dtype suffix and extension
    std::string dtype;
};

bool is_dtype(const std::string & name) {
    return name == "fp32" || std::any_of(std::begin(kDtypes), std::end(kDtypes), [&](const auto & d) { return name == d.first; });
}

// The bits of activations and weights, as in "a8w8"
bool is_bits(const std::string & name) {
    const size_t w = name.find('w');
    const auto   number = [](const std::string & s) { return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos; };
    return name[0] == 'a' && w != std::string::npos && number(name.substr(1, w - 1)) && number(name.substr(w + 1));
}

// Splits "<graph>[_<dtype>].tflite"; "-" can be in place of "_". An end that is not known belongs to the graph, which keeps the file.
std::optional<GraphName> tflite_name(const std::string & name) {
    if (!ends_with(name, ".tflite")) return std::nullopt;
    const std::string stem = name.substr(0, name.size() - 7);
    const size_t      cut  = stem.find_last_of("_-/");
    if (cut != std::string::npos && stem[cut] != '/' && cut + 1 < stem.size()) {
        const std::string dtype = tflite_dtype(stem.substr(cut + 1));
        if (is_dtype(dtype) || is_bits(dtype)) return GraphName{ stem.substr(0, cut), dtype };
    }
    return GraphName{ stem, "fp32" };
}

// Splits "<graph><suffix>.onnx" and "<graph><suffix>.onnx_data[_N]"; nothing for other files.
std::optional<GraphName> graph_name(const std::string & name) {
    const size_t dot = name.rfind(".onnx");
    if (dot == std::string::npos) return tflite_name(name);
    const std::string rest = name.substr(dot + 5);
    if (!rest.empty()) {
        if (rest.rfind("_data", 0) != 0) return std::nullopt;
        const std::string number = rest.substr(5);
        if (!number.empty() && (number.size() < 2 || number[0] != '_' ||
                                number.find_first_not_of("0123456789", 1) != std::string::npos)) {
            return std::nullopt;
        }
    }
    const std::string stem = name.substr(0, dot);
    for (const auto & [dtype, suffix] : kDtypes) {
        if (ends_with(stem, suffix)) return GraphName{ stem.substr(0, stem.size() - std::strlen(suffix)), dtype };
    }
    return GraphName{ stem, "fp32" };
}

} // namespace

void select_dtypes(std::vector<FileEntry> & files, const std::vector<std::string> & dtypes, const std::function<void(const std::string &)> & warn) {
    if (dtypes.empty()) return;
    for (const auto & dtype : dtypes) {
        if (!is_dtype(dtype) && !is_bits(dtype)) throw Error("unknown dtype '" + dtype + "'");
    }
    const auto wanted = [&](const std::string & dtype) {
        return std::find(dtypes.begin(), dtypes.end(), dtype) != dtypes.end();
    };
    std::map<std::string, bool> available; // graph -> has a wanted dtype
    for (const auto & file : files) {
        if (const auto g = graph_name(file.name)) available[g->graph] |= wanted(g->dtype);
    }
    for (const auto & [graph, ok] : available) {
        if (!ok && warn) warn("'" + graph + "' has none of the dtypes; keeping all that it has");
    }
    files.erase(std::remove_if(files.begin(), files.end(),
                               [&](const FileEntry & file) {
                                   const auto g = graph_name(file.name);
                                   return g && available[g->graph] && !wanted(g->dtype);
                               }),
                files.end());
}

} // namespace transformers
