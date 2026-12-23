#pragma once

#include "transformers/error.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace transformers {

// Waits until a file is on the disk.
void sync_file(const std::filesystem::path & path);

// Writes next to `target` and renames at the end, so that nobody sees a partial file.
class AtomicFile {
public:
    // `only_owner`: other users of the computer cannot read it, where the system has such permissions.
    explicit AtomicFile(std::filesystem::path target, bool only_owner = false) : target_(std::move(target)), temp_(target_) {
        temp_ += ".tmp-" + std::to_string(std::random_device{}());
        out_.open(temp_, std::ios::binary | std::ios::trunc);
        if (!out_) throw Error("cannot write " + temp_.u8string());
        if (!only_owner) return;
        std::error_code failed; // some file systems have none
        std::filesystem::permissions(temp_, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, failed);
    }
    ~AtomicFile() {
        if (committed_) return;
        out_.close();
        std::error_code ignored;
        std::filesystem::remove(temp_, ignored);
    }

    void write(const void * data, size_t n) {
        out_.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
        if (!out_) throw Error("cannot write " + temp_.u8string() + " (is the disk full?)");
        position_ += n;
    }

    void pad_to(uint64_t position) {
        static const char zeros[4096] = {};
        while (position_ < position) write(zeros, static_cast<size_t>(std::min<uint64_t>(sizeof zeros, position - position_)));
    }

    // `sync`: a computer that loses power later cannot leave a file that looks complete and is not.
    void commit(bool sync = false) {
        out_.close();
        if (!out_) throw Error("cannot write " + temp_.u8string());
        if (sync) sync_file(temp_);
        std::filesystem::rename(temp_, target_);
        committed_ = true;
    }

private:
    std::filesystem::path target_;
    std::filesystem::path temp_;
    std::ofstream         out_;
    uint64_t              position_  = 0;
    bool                  committed_ = false;
};

} // namespace transformers
