#include "transformers/error.h"
#include "transformers/source.h"

#include <algorithm>
#include <mutex>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <cerrno>
#    include <cstring>
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace transformers {

namespace {

#ifdef _WIN32

std::string last_error() {
    return "Windows error " + std::to_string(GetLastError());
}

class File {
public:
    explicit File(const std::filesystem::path & path) : path_(path) {
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        LARGE_INTEGER size;
        if (handle_ == INVALID_HANDLE_VALUE || !GetFileSizeEx(handle_, &size)) {
            const auto why = last_error();
            if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
            throw Error("cannot open " + path.u8string() + ": " + why);
        }
        size_ = static_cast<uint64_t>(size.QuadPart);
    }
    ~File() { CloseHandle(handle_); }
    File(const File &)             = delete;
    File & operator=(const File &) = delete;

    size_t read_some(uint64_t offset, void * dst, size_t n) const {
        OVERLAPPED at{};
        at.Offset     = static_cast<DWORD>(offset);
        at.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD got     = 0;
        if (!ReadFile(handle_, dst, static_cast<DWORD>(std::min<size_t>(n, 1u << 30)), &got, &at)) {
            throw Error("cannot read " + path_.u8string() + ": " + last_error());
        }
        return got;
    }

    static uint64_t granularity() {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwAllocationGranularity;
    }

    void * map(uint64_t offset, size_t n) const {
        const HANDLE mapping = CreateFileMappingW(handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) throw Error("cannot map " + path_.u8string() + ": " + last_error());
        void *     base = MapViewOfFile(mapping, FILE_MAP_READ, static_cast<DWORD>(offset >> 32), static_cast<DWORD>(offset), n);
        const auto why  = base ? std::string() : last_error();
        CloseHandle(mapping); // the view keeps the mapping alive
        if (!base) throw Error("cannot map " + path_.u8string() + ": " + why);
        return base;
    }

    static void unmap(void * base, size_t) { UnmapViewOfFile(base); }

    const std::filesystem::path & path() const { return path_; }
    uint64_t                      size() const { return size_; }

private:
    std::filesystem::path path_;
    HANDLE                handle_ = INVALID_HANDLE_VALUE;
    uint64_t              size_   = 0;
};

#else

class File {
public:
    explicit File(const std::filesystem::path & path) : path_(path) {
        fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st;
        if (fd_ < 0 || fstat(fd_, &st) != 0) {
            const std::string why = std::strerror(errno);
            if (fd_ >= 0) close(fd_);
            throw Error("cannot open " + path.u8string() + ": " + why);
        }
        size_ = static_cast<uint64_t>(st.st_size);
    }
    ~File() { close(fd_); }
    File(const File &)             = delete;
    File & operator=(const File &) = delete;

    size_t read_some(uint64_t offset, void * dst, size_t n) const {
        ssize_t got;
        do {
            got = pread(fd_, dst, std::min<size_t>(n, 1u << 30), static_cast<off_t>(offset));
        } while (got < 0 && errno == EINTR);
        if (got < 0) throw Error("cannot read " + path_.u8string() + ": " + std::strerror(errno));
        return static_cast<size_t>(got);
    }

    static uint64_t granularity() { return static_cast<uint64_t>(sysconf(_SC_PAGESIZE)); }

    void * map(uint64_t offset, size_t n) const {
        void * base = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd_, static_cast<off_t>(offset));
        if (base == MAP_FAILED) throw Error("cannot map " + path_.u8string() + ": " + std::strerror(errno));
        return base;
    }

    static void unmap(void * base, size_t n) { munmap(base, n); }

    const std::filesystem::path & path() const { return path_; }
    uint64_t                      size() const { return size_; }

private:
    std::filesystem::path path_;
    int                   fd_   = -1;
    uint64_t              size_ = 0;
};

#endif

// A range of an open file. Each range maps only itself, so that a large container does not have to
// fit in a 32-bit address space.
class FileBlob final : public Blob {
public:
    FileBlob(std::shared_ptr<const File> file, uint64_t offset, uint64_t size)
        : file_(std::move(file)), offset_(offset), size_(size) {}

    ~FileBlob() override {
        if (base_) File::unmap(base_, mapped_);
    }

    uint64_t size() const override { return size_; }

    void read(uint64_t offset, void * dst, size_t n) const override {
        check(offset, n);
        auto * out = static_cast<uint8_t *>(dst);
        for (size_t done = 0; done < n;) {
            const size_t got = file_->read_some(offset_ + offset + done, out + done, n - done);
            if (got == 0) throw Error("unexpected end of " + file_->path().u8string());
            done += got;
        }
    }

    const uint8_t * data() const override {
        std::call_once(once_, [this] {
            if (size_ == 0) return;
            const uint64_t lead = offset_ % File::granularity();
            if (size_ > SIZE_MAX - lead) throw Error("file is too large to map: " + file_->path().u8string());
            mapped_ = static_cast<size_t>(size_ + lead);
            base_   = file_->map(offset_ - lead, mapped_);
            data_   = static_cast<const uint8_t *>(base_) + lead;
        });
        return data_;
    }

    BlobPtr slice(uint64_t offset, uint64_t n) const override {
        check(offset, n);
        return std::make_shared<FileBlob>(file_, offset_ + offset, n);
    }

    std::optional<FileRegion> region() const override { return FileRegion{ file_->path(), offset_, size_ }; }

private:
    void check(uint64_t offset, uint64_t n) const {
        if (offset > size_ || n > size_ - offset) throw Error("read past the end of " + file_->path().u8string());
    }

    std::shared_ptr<const File> file_;
    uint64_t                    offset_;
    uint64_t                    size_;
    mutable std::once_flag      once_;
    mutable void *              base_   = nullptr;
    mutable size_t              mapped_ = 0;
    mutable const uint8_t *     data_   = nullptr;
};

} // namespace

BlobPtr open_file(const std::filesystem::path & path) {
    auto       file = std::make_shared<const File>(path);
    const auto size = file->size();
    return std::make_shared<FileBlob>(std::move(file), 0, size);
}

} // namespace transformers
