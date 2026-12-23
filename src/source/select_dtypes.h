#pragma once

#include "transformers/source.h"

#include <functional>

namespace transformers {

// Removes the graphs of other dtypes, and their data. See gtuf::PackOptions::dtypes.
void select_dtypes(std::vector<FileEntry> & files, const std::vector<std::string> & dtypes, const std::function<void(const std::string &)> & warn);

} // namespace transformers
