#pragma once

#include "transformers/generation.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace transformers::serve {

// What a model has computed for a chat
struct CachedChat {
    std::string                   text; // what identifies it: its prompt
    std::shared_ptr<DecoderCache> cache;
    uint64_t                      used = 0;
    std::string                   file; // that it came from; empty once it is used
};

// Those of one model in a directory: a file for each cache, and <model>.json that says which chats they are of. It is written last, so
// what was saved before stays good until then. For one server at a time.
class SavedChats {
public:
    SavedChats(std::filesystem::path directory, const std::string & model); // makes the directory

    std::vector<CachedChat> load() const; // the last used one last; leaves out what cannot be read, and says so
    void                    save(std::vector<CachedChat> chats) const;

private:
    std::filesystem::path    index() const;
    bool                     is_mine(const std::string & file) const;
    std::vector<std::string> files() const; // that the index names

    std::filesystem::path directory_;
    std::string           model_, prefix_;
};

} // namespace transformers::serve
