#pragma once

#include "transformers/source.h"

#include <functional>
#include <set>
#include <string>

// EPContext nodes: what an execution provider such as QNN has compiled before, often in files of its own
namespace transformers::onnx {

// The files that the EPContext nodes of the graph name.
std::set<std::string> context_files(const Blob & model);

// Puts these files into the graph, for when the provider would not find them next to it. `append` adds the content of
// one to a string.
std::string embed_contexts(const Blob & model, const std::function<void(const std::string & file, std::string & out)> & append);

// Gives these files other names in the graph.
std::string rename_contexts(const Blob & model, const std::function<std::string(const std::string & file)> & name_of);

} // namespace transformers::onnx
