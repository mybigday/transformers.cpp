#include "transformers/source.h"

#include "transformers/error.h"
#include "transformers/gtuf.h"

#include <algorithm>
#include <cstring>

namespace fs = std::filesystem;

namespace transformers {

std::string Blob::text() const {
    std::string s(static_cast<size_t>(size()), '\0');
    if (!s.empty()) read(0, s.data(), s.size());
    return s;
}

BlobPtr ModelSource::get(const std::string & name) const {
    if (auto blob = find(name)) return blob;
    throw Error("model has no file '" + name + "'");
}

void check_file_name(const std::string & name) {
    const auto fail = [&] { throw Error("invalid file name '" + name + "' in model"); };
    if (name.empty()) fail();
    for (const unsigned char c : name) {
        if (c < 0x20 || c == 0x7f || c == '\\' || c == ':') fail();
    }
    for (size_t start = 0; start <= name.size();) {
        const size_t      end  = std::min(name.find('/', start), name.size());
        const std::string part = name.substr(start, end - start);
        if (part.empty() || part == "." || part == "..") fail();
        start = end + 1;
    }
}

namespace {

class MemoryBlob final : public Blob {
public:
    MemoryBlob(const uint8_t * data, uint64_t size, std::shared_ptr<const void> owner)
        : data_(data), size_(size), owner_(std::move(owner)) {}

    uint64_t        size() const override { return size_; }
    const uint8_t * data() const override { return data_; }

    void read(uint64_t offset, void * dst, size_t n) const override {
        check(offset, n);
        if (n) std::memcpy(dst, data_ + offset, n);
    }

    BlobPtr slice(uint64_t offset, uint64_t n) const override {
        check(offset, n);
        return std::make_shared<MemoryBlob>(data_ + offset, n, owner_);
    }

private:
    void check(uint64_t offset, uint64_t n) const {
        if (offset > size_ || n > size_ - offset) throw Error("read out of bounds");
    }

    const uint8_t *             data_;
    uint64_t                    size_;
    std::shared_ptr<const void> owner_;
};

class DirectorySource final : public ModelSource {
public:
    explicit DirectorySource(fs::path root) : root_(std::move(root)) {}

    std::vector<FileEntry> list() const override {
        std::vector<FileEntry> files;
        // Directory symlinks are not followed; file symlinks are (the Hugging Face cache uses them).
        for (auto it = fs::recursive_directory_iterator(root_); it != fs::recursive_directory_iterator(); ++it) {
            const auto leaf = it->path().filename().u8string();
            if (it->is_directory()) {
                if (leaf == ".git" || leaf == ".cache") it.disable_recursion_pending();
                continue;
            }
            if (it->is_regular_file()) {
                files.push_back({ it->path().lexically_relative(root_).generic_u8string(), it->file_size() });
            }
        }
        std::sort(files.begin(), files.end(), [](const auto & a, const auto & b) { return a.name < b.name; });
        return files;
    }

    BlobPtr find(const std::string & name) const override {
        check_file_name(name);
        const fs::path path = root_ / fs::u8path(name);
        return fs::is_regular_file(path) ? open_file(path) : nullptr;
    }

private:
    fs::path root_;
};

class GtufSource final : public ModelSource {
public:
    explicit GtufSource(BlobPtr file) : file_(std::move(file)), header_(gtuf::read_header(*file_)) {}

    std::vector<FileEntry> list() const override {
        std::vector<FileEntry> files;
        for (const auto & [name, entry] : header_.files) files.push_back({ name, entry.size });
        return files;
    }

    BlobPtr find(const std::string & name) const override {
        const auto it = header_.files.find(name);
        return it == header_.files.end() ? nullptr : file_->slice(it->second.offset, it->second.size);
    }

private:
    BlobPtr      file_;
    gtuf::Header header_;
};

} // namespace

BlobPtr memory_blob(const void * data, size_t size, std::shared_ptr<const void> owner) {
    return std::make_shared<MemoryBlob>(static_cast<const uint8_t *>(data), size, std::move(owner));
}

ModelSourcePtr open_gtuf(BlobPtr container) {
    return std::make_shared<GtufSource>(std::move(container));
}

ModelSourcePtr open_directory(const fs::path & dir) {
    if (!fs::is_directory(dir)) throw Error("not a directory: " + dir.u8string());
    return std::make_shared<DirectorySource>(dir);
}

ModelSourcePtr open_model(const fs::path & path) {
    if (fs::is_directory(path)) return open_directory(path);
    if (!fs::is_regular_file(path)) throw Error("no such model: " + path.u8string());
    auto file = open_file(path);
    if (is_litertlm(*file)) return open_litertlm(std::move(file));
    if (!gtuf::is_gtuf(*file)) throw Error("not a model directory, a GTUF file or a .litertlm file: " + path.u8string());
    return open_gtuf(std::move(file));
}

} // namespace transformers
