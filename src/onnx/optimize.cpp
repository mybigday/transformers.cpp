#include "transformers/optimize.h"

#include "nlohmann/json.hpp"
#include "onnx/external_data.h"
#include "onnx/rewrites/attention_fusion.h"
#include "onnx/rewrites/linear_attention_fusion.h"
#include "onnx/rewrites/lm_head_quantization.h"
#include "source/select_dtypes.h"
#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

namespace transformers {

namespace {

constexpr uint64_t kLargestFile = 2000000000; // browsers cannot read more than 2 GiB at once
const char * const kSelf        = "tfcpp:model";
const char * const kNew         = "tfcpp:new";

// Blobs one after another, with zeros between them
class Parts : public Blob {
public:
    uint64_t size() const override { return size_; }

    void read(uint64_t offset, void * dst, size_t n) const override {
        if (offset > size_ || n > size_ - offset) throw Error("read out of bounds");
        auto * out = static_cast<uint8_t *>(dst);
        std::fill_n(out, n, static_cast<uint8_t>(0));
        auto it = parts_.upper_bound(offset);
        if (it != parts_.begin()) --it;
        for (; it != parts_.end() && it->first < offset + n; ++it) {
            const uint64_t from = std::max(offset, it->first), to = std::min(offset + n, it->first + it->second->size());
            if (from < to) it->second->read(from - it->first, out + (from - offset), static_cast<size_t>(to - from));
        }
    }

    BlobPtr slice(uint64_t offset, uint64_t size) const override {
        if (offset > size_ || size > size_ - offset) throw Error("slice out of bounds");
        auto out = std::make_shared<Parts>();
        for (const auto & [begin, part] : parts_) {
            const uint64_t from = std::max(offset, begin), to = std::min(offset + size, begin + part->size());
            if (from < to) out->parts_[from - offset] = part->slice(from - begin, to - from);
        }
        out->size_ = size;
        return out;
    }

    // Returns where it is.
    uint64_t append(const BlobPtr & part) {
        const uint64_t alignment = part->size() >= 1 << 20 ? 65536 : 64; // for mapping large ones
        const uint64_t at        = (size_ + alignment - 1) / alignment * alignment;
        if (part->size()) parts_[at] = part;
        size_ = at + part->size();
        return at;
    }

private:
    std::map<uint64_t, BlobPtr> parts_;
    uint64_t                    size_ = 0;
};

class Files : public ModelSource {
public:
    std::vector<FileEntry> list() const override {
        std::vector<FileEntry> out;
        for (const auto & [name, blob] : files) out.push_back({ name, blob->size() });
        return out;
    }
    BlobPtr find(const std::string & name) const override {
        const auto it = files.find(name);
        return it == files.end() ? nullptr : it->second;
    }

    std::map<std::string, BlobPtr> files;
};

BlobPtr blob_of(std::string bytes) {
    const auto owner = std::make_shared<const std::string>(std::move(bytes));
    return memory_blob(owner->data(), owner->size(), owner);
}

struct Changed {
    BlobPtr              model;
    std::vector<BlobPtr> data; // <file>_data, <file>_data_1, ...
};

std::optional<Changed> change(const ModelSource & source, const std::string & file, const OptimizeOptions & options) {
    const auto model = source.get(file);
    const auto from  = [&](const std::string & location) { return location == kSelf ? model : source.get(onnx::data_name(file, location)); };

    // All large weights external, so that the graph can be copied. Those of graphs inside of others go into the graph: not
    // everything that loads ONNX files finds external data there.
    onnx::RewriteOptions outside;
    outside.external    = [&](const std::string & location) { return onnx::Target{ location, 0, from(location)->size() }; };
    outside.self        = onnx::Target{ kSelf, 0, model->size() };
    outside.read_nested = [&](const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out) { onnx::append_range(*from(location), offset, length, out); };
    std::string graph   = onnx::rewrite(*model, outside).model;

    const auto  log = [&](const std::string & what) { if (options.log) options.log(file + ": " + what); };
    bool        changed = false;
    std::string fresh;
    const auto  use = [&](std::optional<std::string> result, const char * what) {
        if (!result) return;
        graph   = std::move(*result);
        changed = true;
        log(what);
    };
    if (options.quantize_head) use(onnx::quantize_head(*memory_blob(graph.data(), graph.size()), outside.read_nested, kNew, fresh), "the weights for the logits have 8 bits now");
    if (options.fuse_operators) {
        use(onnx::fuse_attention(*memory_blob(graph.data(), graph.size()), outside.read_nested), "attention is one operator now");
        use(onnx::fuse_linear_attention(*memory_blob(graph.data(), graph.size())), "loops are LinearAttention now");
    }
    if (!changed) return std::nullopt;

    // Only the weights that are still in use
    const auto        added = blob_of(std::move(fresh));
    const std::string name  = file.substr(file.rfind('/') + 1) + "_data";
    std::vector<std::shared_ptr<Parts>>                                   data;
    std::map<std::tuple<std::string, uint64_t, uint64_t>, onnx::Place>    places;
    onnx::RewriteOptions                                                  together;
    together.move = [&](const onnx::Place & place) {
        const auto blob = place.location == kNew ? added : from(place.location);
        if (place.offset > blob->size()) throw Error("external data '" + place.location + "' is too short for the model that refers to it");
        const uint64_t length    = place.length.value_or(blob->size() - place.offset);
        const auto [it, missing] = places.try_emplace({ place.location, place.offset, length });
        if (missing) {
            if (data.empty() || (data.back()->size() && data.back()->size() + length > kLargestFile)) data.push_back(std::make_shared<Parts>());
            const uint64_t at = data.back()->append(blob->slice(place.offset, length));
            it->second        = { data.size() == 1 ? name : name + "_" + std::to_string(data.size() - 1), at, length };
        }
        return it->second;
    };
    Changed out;
    out.model = blob_of(onnx::rewrite(*memory_blob(graph.data(), graph.size()), together).model);
    out.data.assign(data.begin(), data.end());
    return out;
}

// transformers.js asks config.json how many data files each graph has.
void count_data_files(Files & repo, const OptimizeOptions & options) {
    const auto config = repo.find("config.json");
    if (!config) return;
    try {
        auto  json   = nlohmann::ordered_json::parse(config->text());
        auto  counts = nlohmann::ordered_json::object();
        auto & js    = json["transformers.js_config"];
        for (const auto & [name, blob] : repo.files) {
            if (!ends_with(name, ".onnx")) continue;
            int count = 0;
            while (repo.files.count(name + "_data" + (count ? "_" + std::to_string(count) : ""))) ++count;
            if (count) counts[name.substr(name.rfind('/') + 1)] = count;
        }
        js["use_external_data_format"] = std::move(counts);
        repo.files["config.json"]      = blob_of(json.dump(2) + "\n");
    } catch (const nlohmann::json::exception & e) {
        if (options.warn) options.warn(std::string("config.json stays as it is, and transformers.js may not find the weights: ") + e.what());
    }
}

} // namespace

ModelSourcePtr optimize(const ModelSourcePtr & source, const OptimizeOptions & options) {
    auto files = source->list();
    select_dtypes(files, options.dtypes, options.warn);
    auto out = std::make_shared<Files>();
    for (const auto & file : files) out->files[file.name] = source->get(file.name);

    std::set<std::string>          needed, unused; // data files, by the graphs that stay and those that change
    std::map<std::string, Changed> changes;
    for (const auto & file : files) {
        if (!ends_with(file.name, ".onnx")) continue;
        auto   changed = change(*source, file.name, options);
        auto & names   = changed ? unused : needed;
        for (const auto & location : onnx::external_locations(*source->get(file.name))) names.insert(onnx::data_name(file.name, location));
        if (changed) changes.emplace(file.name, std::move(*changed));
    }
    if (changes.empty()) {
        if (options.warn) options.warn("nothing to change");
        return out;
    }
    for (const auto & name : unused) {
        if (!needed.count(name)) out->files.erase(name);
    }
    for (auto & [name, changed] : changes) {
        out->files[name] = changed.model;
        for (size_t i = 0; i < changed.data.size(); ++i) {
            const std::string data = name + "_data" + (i ? "_" + std::to_string(i) : "");
            if (needed.count(data)) throw Error("'" + data + "' is in use by another graph");
            out->files[data] = changed.data[i];
        }
    }
    count_data_files(*out, options);
    return out;
}

} // namespace transformers
