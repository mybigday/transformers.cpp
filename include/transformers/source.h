#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace transformers {

/// Where the bytes of a blob are on disk, for runtimes that map files themselves.
struct FileRegion {
    std::filesystem::path path;
    uint64_t              offset = 0;
    uint64_t              size   = 0;
};

/// Immutable bytes of one file of a model. Holding the shared_ptr keeps the bytes valid.
class Blob {
public:
    virtual ~Blob() = default;

    virtual uint64_t size() const = 0;

    /// Copies [offset, offset + n) into dst; throws when the range is out of bounds.
    virtual void read(uint64_t offset, void * dst, size_t n) const = 0;

    /// The whole blob in addressable memory, mapped on first use. nullptr when that is not possible
    /// (e.g. a browser Blob).
    virtual const uint8_t * data() const { return nullptr; }

    /// A part of this blob; throws when the range is out of bounds.
    virtual std::shared_ptr<const Blob> slice(uint64_t offset, uint64_t size) const = 0;

    /// Set when the bytes are a part of a file.
    virtual std::optional<FileRegion> region() const { return std::nullopt; }

    /// Copies the whole blob. Meant for small files (JSON, tokenizers).
    std::string text() const;
};

using BlobPtr = std::shared_ptr<const Blob>;

struct FileEntry {
    std::string name; ///< path in the model repo, with '/' separators
    uint64_t    size = 0;
};

/// A model repo: named files, wherever they are stored.
class ModelSource {
public:
    virtual ~ModelSource() = default;

    virtual std::vector<FileEntry> list() const                          = 0;
    virtual BlobPtr                find(const std::string & name) const = 0; ///< nullptr when absent

    BlobPtr get(const std::string & name) const; ///< throws when absent
    bool    contains(const std::string & name) const { return find(name) != nullptr; }
};

using ModelSourcePtr = std::shared_ptr<const ModelSource>;

/// Opens a repo directory, a GTUF file or a .litertlm file, by what the path is.
ModelSourcePtr open_model(const std::filesystem::path & path);

ModelSourcePtr open_directory(const std::filesystem::path & dir);

/// Opens a GTUF container that is itself a blob: a file, a memory buffer, or a browser Blob.
ModelSourcePtr open_gtuf(BlobPtr container);

/// Opens a model of LiteRT-LM, for the LiteRT backend. Its parts have the names of files in a repo: model.tflite,
/// tokenizer.json, chat_template.jinja, and configs that are made of its metadata.
ModelSourcePtr open_litertlm(BlobPtr container);
bool           is_litertlm(const Blob & file);

/// Opens a file for reading and mapping. The file must not be modified while the blob is alive.
BlobPtr open_file(const std::filesystem::path & path);

/// Wraps caller memory; `owner` (optional) is released with the blob.
BlobPtr memory_blob(const void * data, size_t size, std::shared_ptr<const void> owner = nullptr);

/// Throws unless `name` is a relative '/'-separated path without empty, "." or ".." parts and
/// without characters that some platform cannot store (backslash, colon, control characters).
void check_file_name(const std::string & name);

} // namespace transformers
