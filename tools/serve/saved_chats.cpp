#include "saved_chats.h"

#include "api_error.h"
#include "transformers/error.h"
#include "transformers/source.h"
#include "utils/atomic_file.h"

#include <algorithm>
#include <cstdio>
#include <random>

namespace fs = std::filesystem;

namespace transformers::serve {

namespace {

// Only letters, digits and a few others, and another name for each other text
std::string file_name(const std::string & text) {
    std::string out;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || (c == '.' && !out.empty())) {
            out += c;
        } else {
            out += '%';
            out += "0123456789ABCDEF"[byte >> 4];
            out += "0123456789ABCDEF"[byte & 15];
        }
    }
    return out;
}

} // namespace

SavedChats::SavedChats(fs::path directory, const std::string & model) : directory_(std::move(directory)), model_(model), prefix_(file_name(model)) {
    std::error_code failed;
    fs::create_directories(directory_, failed);
    if (!fs::is_directory(directory_)) throw Error("cannot make the directory " + directory_.u8string());
}

// As save() names them, so never outside of the directory
bool SavedChats::is_mine(const std::string & file) const {
    const std::string start = prefix_ + "-", end = ".safetensors";
    if (file.size() <= start.size() + end.size() || file.compare(0, start.size(), start) != 0 || file.compare(file.size() - end.size(), end.size(), end) != 0) return false;
    return file.find_first_not_of("0123456789", start.size()) == file.size() - end.size();
}

fs::path SavedChats::index() const { return directory_ / (prefix_ + ".json"); }

std::vector<CachedChat> SavedChats::load() const {
    std::vector<CachedChat> out;
    if (!fs::exists(index())) return out;
    try {
        const Json listed = Json::parse(open_file(index())->text());
        for (const auto & one : listed.at("chats")) {
            CachedChat chat;
            chat.text = one.at("text").get<std::string>();
            chat.file = one.at("file").get<std::string>();
            if (!is_mine(chat.file)) throw Error("'" + chat.file + "' is not the name of a cache");
            try {
                chat.cache = DecoderCache::load(directory_ / chat.file);
                out.push_back(std::move(chat));
            } catch (const std::exception & e) {
                std::fprintf(stderr, "%s: a saved chat is left out: %s\n", model_.c_str(), e.what());
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s: cannot read the saved chats: %s\n", model_.c_str(), e.what());
    }
    return out;
}

std::vector<std::string> SavedChats::files() const {
    std::vector<std::string> out;
    try {
        if (!fs::exists(index())) return out;
        const Json listed = Json::parse(open_file(index())->text());
        for (const auto & one : listed.at("chats")) out.push_back(one.at("file").get<std::string>());
    } catch (const std::exception &) {
        out.clear(); // it is not known whose they are
    }
    out.erase(std::remove_if(out.begin(), out.end(), [&](const std::string & file) { return !is_mine(file); }), out.end());
    return out;
}

void SavedChats::save(std::vector<CachedChat> chats) const {
    std::sort(chats.begin(), chats.end(), [](const CachedChat & a, const CachedChat & b) { return a.used < b.used; });
    const auto               before = files();
    std::vector<std::string> now;
    Json                     list = Json::array();
    for (auto & chat : chats) {
        if (!chat.cache || chat.cache->length() == 0) continue;
        if (chat.file.empty()) {
            const std::string file = prefix_ + "-" + std::to_string(std::random_device{}()) + ".safetensors";
            try {
                chat.cache->save(directory_ / file);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "%s: a chat is not saved: %s\n", model_.c_str(), e.what());
                continue;
            }
            chat.file = file;
        }
        list.push_back({ { "file", chat.file }, { "text", chat.text } });
        now.push_back(chat.file);
    }
    if (now.empty() && before.empty()) return;
    const std::string text = Json{ { "chats", list } }.dump(-1, ' ', false, Json::error_handler_t::replace);
    AtomicFile        file(index(), true);
    file.write(text.data(), text.size());
    file.commit();
    for (const auto & old : before) {
        std::error_code ignored;
        if (std::find(now.begin(), now.end(), old) == now.end()) fs::remove(directory_ / old, ignored);
    }
    std::fprintf(stderr, "%s: saved chats: %zu\n", model_.c_str(), now.size());
}

} // namespace transformers::serve
