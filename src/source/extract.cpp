#include "source/extract.h"

#include "source/blob_samples.h"
#include "transformers/error.h"
#include "utils/atomic_file.h"

#include <algorithm>
#include <vector>

namespace transformers {

namespace fs = std::filesystem;

fs::path extract_to(const fs::path & directory, const Blob & blob, const std::string & extension) {
    const auto key_of = [](const Blob & file) {
        Hash hash;
        add_samples(file, hash);
        return hash.text();
    };
    const std::string key      = key_of(blob);
    const fs::path    path     = directory / fs::u8path(key + extension);
    const auto        complete = [&] {
        std::error_code none;
        if (!fs::is_regular_file(path, none)) return false;
        try {
            return key_of(*open_file(path)) == key;
        } catch (const Error &) {
            return false;
        }
    };
    if (complete()) return path;
    try {
        fs::create_directories(directory);
        AtomicFile           out(path);
        std::vector<uint8_t> bytes(1 << 20); // not mapped, so that the file does not count as memory of the process
        for (uint64_t at = 0; at < blob.size();) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(bytes.size(), blob.size() - at));
            blob.read(at, bytes.data(), n);
            out.write(bytes.data(), n);
            at += n;
        }
        out.commit(true);
    } catch (const std::exception & e) {
        if (complete()) return path; // another process was faster, and Windows does not replace a file that is open
        throw Error("cannot write a file of the model into " + directory.u8string() + ": " + e.what());
    }
    return path;
}

} // namespace transformers
