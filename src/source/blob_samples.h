#pragma once

#include "transformers/source.h"
#include "utils/hash.h"

namespace transformers {

// Adds the size of a file, and all of it or samples from the start to the end. Other weights differ nearly everywhere, so this
// tells files apart without reading all of them.
void add_samples(const Blob & file, Hash & hash);

} // namespace transformers
