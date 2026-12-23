// In place of the ggml.h of llama.cpp, of which json.cpp needs only this.
#pragma once

#include <cassert>

#define GGML_ASSERT(x) assert(x)
