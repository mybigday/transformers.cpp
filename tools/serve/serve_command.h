#pragma once

#include <string>
#include <vector>

namespace transformers::serve {

extern const char kServeUsage[];

// `args` are those after "serve". Returns the exit code, or -1 when they are wrong.
int serve_command(const std::vector<std::string> & args);

} // namespace transformers::serve
