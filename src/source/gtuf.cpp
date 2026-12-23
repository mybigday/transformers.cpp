#include "transformers/gtuf.h"

#include "nlohmann/json.hpp"
#include "onnx/external_data.h"
#include "source/select_dtypes.h"
#include "source/graph_formats.h"
#include "transformers/error.h"
#include "utils/atomic_file.h"
#include "utils/string.h"

extern "C" {
#include "sha256/sha256.h"
}

#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>
#include <set>

namespace fs   = std::filesystem;
using json     = nlohmann::json;

namespace transformers::gtuf {

namespace {

[[noreturn]] void fail(const std::string & why) {
    throw Error("invalid GTUF file: " + why);
}

uint64_t align_up(uint64_t n) {
    return (n + kAlignment - 1) / kAlignment * kAlignment;
}

uint64_t load_le(const uint8_t * p, int bytes) {
    uint64_t v = 0;
    for (int i = 0; i < bytes; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

void store_le(std::string & out, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<char>(v >> (8 * i)));
}

// Parses the header, rejecting what parsers disagree about: duplicate keys and absurd nesting.
json parse_header(const std::string & text) {
    std::vector<std::set<std::string>> keys;
    const auto check = [&](int depth, json::parse_event_t event, json & value) {
        if (depth > 64) fail("header is nested too deeply");
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::object_end) keys.pop_back();
        if (event == json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second) {
            fail("duplicate key '" + value.get<std::string>() + "' in header");
        }
        return true;
    };
    try {
        return json::parse(text, check);
    } catch (const json::exception & e) {
        fail(std::string("header is not valid JSON: ") + e.what());
    }
}

uint64_t get_u64(const json & object, const char * key, const std::string & name) {
    const auto it = object.find(key);
    if (it == object.end() || !it->is_number_unsigned()) fail("'" + name + "' has no valid " + key);
    return it->get<uint64_t>();
}

template <typename F> void for_each_chunk(const Blob & blob, F && f) {
    std::vector<uint8_t> buffer(static_cast<size_t>(std::min<uint64_t>(blob.size(), 4u << 20)));
    for (uint64_t pos = 0; pos < blob.size();) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(buffer.size(), blob.size() - pos));
        blob.read(pos, buffer.data(), n);
        f(buffer.data(), n);
        pos += n;
    }
}

std::string sha256(const Blob & blob) {
    sha256_t state;
    sha256_init(&state);
    for_each_chunk(blob, [&](const uint8_t * p, size_t n) { sha256_update(&state, p, n); });
    uint8_t digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    std::string hex;
    for (const uint8_t b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

// ---- writing ----------------------------------------------------------------------------------

json make_metadata(const ModelSource & source, const std::vector<FileEntry> & files, const PackOptions & options) {
    json metadata = json::object();
    if (const auto config = source.find("config.json")) {
        json c;
        try {
            c = json::parse(config->text());
        } catch (const json::exception & e) {
            throw Error(std::string("config.json is not valid JSON: ") + e.what());
        }
        const auto copy = [&](const char * from, const char * to) {
            if (c.is_object() && c.contains(from) && c[from].is_string() && !c[from].get<std::string>().empty()) {
                metadata[to] = c[from];
            }
        };
        copy("model_type", "general.architecture");
        copy("_name_or_path", "general.name");
    } else if (options.warn) {
        options.warn("the repo has no config.json");
    }
    for (const auto & [key, value] : options.metadata) metadata[key] = value;
    if (const auto formats = formats_of(files); !formats.empty()) metadata["general.formats"] = formats; // always what is there
    return metadata;
}

} // namespace

bool is_gtuf(const Blob & file) {
    uint8_t magic[sizeof kMagic];
    if (file.size() < sizeof magic) return false;
    file.read(0, magic, sizeof magic);
    return std::memcmp(magic, kMagic, sizeof magic) == 0;
}

Header read_header(const Blob & file) {
    // Most headers fit in the first read, which matters when each read is a network request.
    std::vector<uint8_t> head(static_cast<size_t>(std::min<uint64_t>(file.size(), 65536)));
    if (head.size() < kPreambleSize) fail("file is too short");
    file.read(0, head.data(), head.size());
    if (std::memcmp(head.data(), kMagic, sizeof kMagic) != 0) fail("bad magic");
    if (const auto version = load_le(&head[8], 4); version != kVersion) {
        fail("unsupported version " + std::to_string(version));
    }
    if (load_le(&head[12], 4) != 0) fail("unsupported flags");
    const uint64_t length = load_le(&head[16], 8);

    Header header;
    header.file_size = load_le(&head[24], 8);
    if (header.file_size != file.size()) {
        fail("the file has " + std::to_string(file.size()) + " bytes, expected " + std::to_string(header.file_size) +
             " (incomplete download?)");
    }
    if (length > kMaxHeaderSize || length > header.file_size - kPreambleSize) fail("bad header length");

    header.json.assign(reinterpret_cast<const char *>(head.data()) + kPreambleSize,
                       static_cast<size_t>(std::min<uint64_t>(length, head.size() - kPreambleSize)));
    if (const size_t have = header.json.size(); have < length) {
        header.json.resize(static_cast<size_t>(length));
        file.read(kPreambleSize + have, &header.json[have], static_cast<size_t>(length) - have);
    }

    const json root = parse_header(header.json);
    if (!root.is_object() || !root.contains("files") || !root["files"].is_object()) fail("header has no files");
    // A file without contents may end right after the header.
    header.data_offset  = std::min(align_up(kPreambleSize + length), header.file_size);
    const uint64_t room = header.file_size - header.data_offset;

    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto & [name, value] : root["files"].items()) {
        check_file_name(name);
        if (!value.is_object()) fail("'" + name + "' is not an object");
        Entry          entry;
        const uint64_t offset = get_u64(value, "offset", name);
        entry.size            = get_u64(value, "size", name);
        if (offset % kAlignment != 0) fail("'" + name + "' is not aligned");
        if (entry.size > 0 && (offset > room || entry.size > room - offset)) fail("'" + name + "' is out of bounds");
        entry.offset = entry.size > 0 ? header.data_offset + offset : header.data_offset;
        if (const auto hash = value.find("sha256"); hash != value.end()) {
            if (!hash->is_string()) fail("'" + name + "' has an invalid sha256");
            entry.sha256 = hash->get<std::string>();
        }
        if (entry.size > 0) ranges.emplace_back(entry.offset, entry.size);
        header.files.emplace(name, std::move(entry));
    }

    for (const auto & [name, entry] : header.files) {
        for (size_t slash = name.find('/'); slash != std::string::npos; slash = name.find('/', slash + 1)) {
            if (header.files.count(name.substr(0, slash))) fail("'" + name + "' is inside another file");
        }
    }
    // Files may share their contents, but not overlap in part.
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i] != ranges[i - 1] && ranges[i].first < ranges[i - 1].first + ranges[i - 1].second) {
            fail("files overlap");
        }
    }
    return header;
}

void pack(const ModelSource & source, const fs::path & out, const PackOptions & options) {
    auto files = source.list();
    // An earlier output inside the repo directory is not a part of the model.
    files.erase(std::remove_if(files.begin(), files.end(),
                               [&](const FileEntry & file) {
                                   std::error_code ignored;
                                   const auto      region = source.get(file.name)->region();
                                   return region && region->offset == 0 && fs::equivalent(region->path, out, ignored);
                               }),
                files.end());
    select_dtypes(files, options.dtypes, options.warn);
    if (files.empty()) throw Error("nothing to pack");

    std::set<std::string> names;
    for (const auto & file : files) {
        check_file_name(file.name);
        names.insert(file.name);
    }
    for (const auto & file : files) {
        if (!ends_with(file.name, ".onnx")) continue;
        for (const auto & location : onnx::external_locations(*source.get(file.name))) {
            const auto data = onnx::data_name(file.name, location);
            if (!names.count(data)) throw Error("'" + file.name + "' needs '" + data + "', which is not in the repo");
        }
    }

    // Small files first: a remote reader gets configs and tokenizers close to the header.
    std::stable_sort(files.begin(), files.end(), [](const auto & a, const auto & b) { return a.size < b.size; });

    json                            index = json::object();
    std::map<std::string, uint64_t> offsets; // by hash
    std::vector<BlobPtr>            contents;
    uint64_t                        end = 0;
    for (const auto & file : files) {
        const auto        blob = source.get(file.name);
        const std::string hash = sha256(*blob);
        const auto [it, added] = offsets.emplace(hash, align_up(end));
        if (added) {
            contents.push_back(blob);
            end = it->second + blob->size();
        }
        index[file.name] = { { "offset", it->second }, { "size", blob->size() }, { "sha256", hash } };
    }

    std::string header;
    try {
        header = json{ { "metadata", make_metadata(source, files, options) }, { "files", std::move(index) } }.dump();
    } catch (const json::exception & e) {
        throw Error(std::string("cannot write the header: ") + e.what()); // e.g. a name that is not UTF-8
    }
    if (header.size() > kMaxHeaderSize) throw Error("the header is too large");
    const uint64_t data_offset = align_up(kPreambleSize + header.size());

    std::string preamble(reinterpret_cast<const char *>(kMagic), sizeof kMagic);
    store_le(preamble, kVersion, 4);
    store_le(preamble, 0, 4);
    store_le(preamble, header.size(), 8);
    store_le(preamble, data_offset + end, 8);

    AtomicFile file(out);
    file.write(preamble.data(), preamble.size());
    file.write(header.data(), header.size());
    uint64_t position = 0;
    for (const auto & blob : contents) {
        position = align_up(position);
        file.pad_to(data_offset + position);
        for_each_chunk(*blob, [&](const uint8_t * p, size_t n) { file.write(p, n); });
        position += blob->size();
    }
    file.pad_to(data_offset + end);
    file.commit();
}

void unpack(const ModelSource & source, const fs::path & dir) {
    if (fs::exists(dir) && !fs::is_empty(dir)) throw Error("not an empty directory: " + dir.u8string());
    for (const auto & entry : source.list()) {
        check_file_name(entry.name);
        const fs::path path = dir / fs::u8path(entry.name);
        fs::create_directories(path.parent_path());
        // Two names can be the same file on a case-insensitive file system.
        if (fs::exists(path)) throw Error("would overwrite " + path.u8string());
        AtomicFile file(path);
        for_each_chunk(*source.get(entry.name), [&](const uint8_t * p, size_t n) { file.write(p, n); });
        file.commit();
    }
}

std::vector<std::string> verify(const Blob & file) {
    std::vector<std::string> bad;
    for (const auto & [name, entry] : read_header(file).files) {
        if (entry.sha256 != sha256(*file.slice(entry.offset, entry.size))) bad.push_back(name);
    }
    return bad;
}

} // namespace transformers::gtuf
