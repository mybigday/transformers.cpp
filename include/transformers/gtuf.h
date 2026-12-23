#pragma once

/// @file
/// GTUF, the single-file model container. The format is specified in docs/gtuf.md.

#include "transformers/source.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace transformers::gtuf {

inline constexpr uint8_t  kMagic[8]      = { 0x89, 'G', 'T', 'U', 'F', '\r', '\n', 0x1a };
inline constexpr uint32_t kVersion       = 1;
inline constexpr uint64_t kAlignment     = 16384;
inline constexpr uint64_t kPreambleSize  = 32;
inline constexpr uint64_t kMaxHeaderSize = 64ull << 20;

struct Entry {
    uint64_t    offset = 0; ///< from the start of the file
    uint64_t    size   = 0;
    std::string sha256;     ///< lowercase hex, empty when absent
};

struct Header {
    uint64_t                     file_size   = 0;
    uint64_t                     data_offset = 0;
    std::map<std::string, Entry> files;
    std::string                  json; ///< the header text, for fields this library does not interpret
};

bool   is_gtuf(const Blob & file);
Header read_header(const Blob & file); ///< throws on anything malformed

struct PackOptions {
    /// Keep only these transformers.js dtypes ("fp32", "q8", "q4f16", ...), or for .tflite also bits such as "a8w8"; empty keeps all. A graph
    /// that exists in none of them is kept in every dtype it has, with a warning.
    std::vector<std::string> dtypes;

    /// Added to the header's "metadata" (over the values derived from config.json). "general.formats" always comes from the files.
    std::map<std::string, std::string> metadata;

    std::function<void(const std::string &)> warn;
};

/// Packs a model repo into `out`, replacing it atomically where the platform allows.
void pack(const ModelSource & source, const std::filesystem::path & out, const PackOptions & options = {});

/// Writes every file of `source` under `dir`, which must be absent or empty.
void unpack(const ModelSource & source, const std::filesystem::path & dir);

/// Recomputes the SHA-256 of every entry; returns the names that do not match.
std::vector<std::string> verify(const Blob & file);

} // namespace transformers::gtuf
