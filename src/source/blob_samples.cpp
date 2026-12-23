#include "source/blob_samples.h"

#include <algorithm>
#include <vector>

namespace transformers {

void add_samples(const Blob & file, Hash & hash) {
    constexpr uint64_t kSamples = 64, kSample = 4096;
    const uint64_t     size = file.size();
    hash.add(&size, sizeof size);
    std::vector<uint8_t> bytes(static_cast<size_t>(std::min(size, kSample)));
    if (bytes.empty()) return;
    const uint64_t last = size - bytes.size(), count = std::min(kSamples, last / kSample + 2);
    for (uint64_t i = 0; i < count; ++i) {
        file.read(last / (count - 1) * i + last % (count - 1) * i / (count - 1), bytes.data(), bytes.size());
        hash.add(bytes.data(), bytes.size());
    }
}

} // namespace transformers
