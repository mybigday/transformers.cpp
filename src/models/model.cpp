#include "transformers/model.h"

#include "models/common/tflite_graph.h"
#include "onnx/external_data.h"
#include "source/graph_formats.h"
#include "source/tflite_dtypes.h"
#include "transformers/error.h"
#include "transformers/registry.h"
#include "utils/hash.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <set>

namespace transformers {

namespace {

// As in transformers.js. Those that come first are preferred when no dtype is asked for.
const std::pair<const char *, const char *> kSuffixes[] = {
    { "fp32", "" },          { "fp16", "_fp16" },   { "q8", "_quantized" }, { "int8", "_int8" },   { "uint8", "_uint8" },
    { "q4", "_q4" },         { "q4f16", "_q4f16" }, { "bnb4", "_bnb4" },    { "q2", "_q2" },       { "q2f16", "_q2f16" },
    { "q1", "_q1" },         { "q1f16", "_q1f16" },
};

// The size of a file, and all of it or samples from the start to the end. Other weights differ nearly everywhere.
void add_file(const Blob & file, Hash & hash) {
    constexpr uint64_t kSamples = 64, kSample = 4096;
    const uint64_t     size = file.size();
    hash.add(&size, sizeof size);
    std::vector<uint8_t> bytes(static_cast<size_t>(std::min(size, kSample)));
    if (bytes.empty()) return;
    const uint64_t last = size - bytes.size(), count = std::min(kSamples, last / kSample + 2);
    for (uint64_t i = 0; i < count; ++i) {
        file.read(last / (count - 1) * i + last % (count - 1) * i / (count - 1), bytes.data(), bytes.size());
        hash.add(bytes.data(), bytes.size());
    }
}

// A graph, and the files that have its weights
void add_graph(const ModelSource & source, const std::string & file, Hash & hash) {
    const BlobPtr graph = source.get(file);
    add_file(*graph, hash);
    if (!ends_with(file, ".onnx")) return;
    std::set<std::string> locations;
    try {
        locations = onnx::external_locations(*graph);
    } catch (const Error &) {
        return; // the backend can read it, so it is no reason to fail
    }
    for (const auto & location : locations) {
        if (const auto data = source.find(onnx::data_name(file, location))) add_file(*data, hash);
    }
}

// The names of .tflite files do not follow one rule: "model_fp32", "tflite_model", or the length of the texts, as in "384-fp16".
// These are the files for a graph by dtype, or by what else the name ends with.
std::map<std::string, std::string> tflite_files(const ModelSource & source, const std::string & folder, const std::string & stem) {
    std::map<std::string, std::string> out;
    std::vector<std::string>           all;
    for (const auto & entry : source.list()) {
        if (!starts_with(entry.name, folder) || !ends_with(entry.name, ".tflite") || entry.name.find('/', folder.size()) != std::string::npos) continue;
        all.push_back(entry.name);
        std::string name = entry.name.substr(folder.size(), entry.name.size() - folder.size() - 7);
        const bool  model = stem == "model";
        if (starts_with(name, stem)) name.erase(0, stem.size());
        else if (model && starts_with(name, "tflite_model")) name.erase(0, 12);
        else if (const size_t digits = std::min(name.find_first_not_of("0123456789"), name.size()); model && digits) name.erase(0, digits);
        else continue;
        if (!name.empty() && name[0] != '_' && name[0] != '-') continue;
        if (!name.empty()) name.erase(0, 1);
        name = tflite_dtype(name);
        const auto added = out.emplace(name, entry.name);
        if (!added.second) throw Error("'" + added.first->second + "' and '" + entry.name + "' are both the " + name + " graph of the model: keep one of them");
    }
    if (out.empty() && stem == "model" && all.size() == 1) out["fp32"] = all[0]; // the name is of no matter
    if (out.empty() && stem == "decoder_model_merged") return tflite_files(source, folder, "decoder_model"); // without a cache there is nothing to merge
    return out;
}

} // namespace

Session & Model::session(const std::string & name) const {
    const auto it = sessions_.find(name);
    if (it == sessions_.end()) throw Error("the model has no graph '" + name + "'");
    return *it->second;
}

ValueMap Model::run(const std::string & name, const ValueMap & values, const std::vector<std::string> & wanted) const {
    Session & graph = session(name);
    ValueMap  feeds;
    for (const auto & input : graph.inputs()) {
        const auto it = values.find(input.name);
        if (it == values.end()) throw Error("the graph '" + name + "' needs the input '" + input.name + "'");
        feeds.insert(*it);
    }
    return graph.run(feeds, wanted);
}

ModelContext::ModelContext(ModelSourcePtr source, std::shared_ptr<Backend> backend, LoadOptions options, std::shared_ptr<const Registry> registry)
    : source_(std::move(source)), backend_(std::move(backend)), options_(std::move(options)), registry_(std::move(registry)) {
    if (!source_ || !backend_ || !registry_) throw Error("a pipeline needs a model, a backend and a registry");
    if (options_.subfolder == LoadOptions().subfolder && backend_->graph_extension() != ".onnx") options_.subfolder.clear(); // it is only usual for ONNX
    config_ = json("config.json");
}

nlohmann::json read_json(const ModelSource & source, const std::string & file) {
    const auto blob = source.find(file);
    if (!blob) return nlohmann::json::object();
    try {
        return nlohmann::json::parse(blob->text());
    } catch (const nlohmann::json::exception & e) {
        throw Error("'" + file + "' is not valid JSON: " + e.what());
    }
}

std::string ModelContext::model_type() const { return string_or(config_, "model_type"); }

bool ModelContext::has_type(std::initializer_list<const char *> types) const {
    return std::find(types.begin(), types.end(), model_type()) != types.end();
}

bool ModelContext::has_architecture(const std::string & suffix) const {
    const auto it = config_.find("architectures");
    if (it == config_.end() || !it->is_array()) return false;
    return std::any_of(it->begin(), it->end(), [&](const nlohmann::json & a) {
        return a.is_string() && ends_with(a.get_ref<const std::string &>(), suffix);
    });
}

std::shared_ptr<const Tokenizer> ModelContext::tokenizer() {
    if (tokenizer_) return tokenizer_;
    auto out = load_tokenizer(*source_);
    // Texts are cut to what the graph takes, which only the tokenizer can do well: it keeps the special tokens at the end.
    if (backend_->graph_extension() == ".tflite") {
        for (const char * name : { "model", "encoder_model" }) {
            if (!has_graph(name)) continue;
            const size_t length = text_length_of(model({ { name, name } })->session(name));
            if (length && (!out->max_length() || length < out->max_length())) out = out->with_max_length(length);
            break;
        }
    }
    return tokenizer_ = out;
}

std::shared_ptr<const Processor> ModelContext::processor() {
    if (!processor_) processor_ = load_processor(*source_, *registry_, source_->contains("tokenizer.json") ? tokenizer() : nullptr);
    return processor_;
}

std::string ModelContext::dtype_of(const std::string & stem) const {
    const auto it = options_.graph_dtypes.find(stem);
    return it != options_.graph_dtypes.end() ? it->second : options_.dtype;
}

std::string ModelContext::find_graph(const std::string & stem) const {
    if (const auto files = other_names(stem); !files.empty()) {
        const std::string wanted = dtype_of(stem);
        if (const auto it = files.find(wanted); it != files.end()) return it->second;
        std::string available;
        for (const auto & [dtype, file] : files) add_to_list(available, dtype);
        if (!wanted.empty()) throw Error("'" + stem + "' is not available as " + wanted + ", only as " + available);
        for (const auto & [dtype, suffix] : kSuffixes) {
            if (const auto it = files.find(dtype); it != files.end()) return it->second;
        }
        if (files.size() == 1) return files.begin()->second;
        throw Error("'" + stem + "' is there as " + available + ": set a dtype");
    }
    const std::string base = (options_.subfolder.empty() ? "" : options_.subfolder + "/") + stem;
    const std::string wanted = dtype_of(stem);
    std::string       available;
    bool              known = wanted.empty();
    for (const auto & [dtype, suffix] : kSuffixes) {
        known |= wanted == dtype;
        const std::string file = base + suffix + backend_->graph_extension();
        if (!source_->contains(file)) continue;
        if (wanted.empty() || wanted == dtype) return file;
        add_to_list(available, dtype);
    }
    if (!known) throw Error("unknown dtype '" + wanted + "'");
    if (available.empty()) {
        check_formats(*source_, *backend_);
        if (stem == "model" && backend_->graph_extension() == ".tflite") {
            std::string others;
            for (const auto & entry : source_->list()) {
                if (ends_with(entry.name, ".tflite")) add_to_list(others, entry.name);
            }
            throw Error("the model has no graph '" + base + ".tflite': name one of these so, keep only one, or set LoadOptions::subfolder to where it is: " + others);
        }
        throw Error("the model has no graph '" + base + backend_->graph_extension() + "'");
    }
    throw Error("'" + base + "' is not available as " + wanted + ", only as " + available);
}

ModelContext ModelContext::part(const std::string & name) const {
    const auto it = options_.parts.find(name);
    if (it == options_.parts.end() || !it->second) throw Error("the model needs another one: set '" + name + "' in LoadOptions::parts");
    LoadOptions options;
    options.subfolder = options_.subfolder;
    options.session   = options_.session;
    options.dtype     = dtype_of(name);
    ModelContext out(it->second, backend_, options, registry_);
    if (!options_.graph_dtypes.count(name) && !out.has_dtype("model", options.dtype)) out.options_.dtype.clear();
    return out;
}

std::shared_ptr<Model> ModelContext::part_or_graph(const std::string & name, const std::string & stem) {
    if (const auto it = options_.parts.find(name); it != options_.parts.end() && it->second) return part(name).model({ { "model", "model" } });
    const std::string base = options_.subfolder.empty() ? stem : options_.subfolder + "/" + stem;
    if (!has_graph(stem)) throw Error("the model needs another one: set '" + name + "' in LoadOptions::parts, or add its graph to this model as '" + base + backend_->graph_extension() + "'");
    ModelContext own(source_, backend_, options_, registry_);
    if (!options_.graph_dtypes.count(stem) && !has_dtype(stem, options_.dtype)) own.options_.dtype.clear();
    return own.model({ { "model", stem } });
}

bool ModelContext::has_dtype(const std::string & stem, const std::string & dtype) const {
    if (other_names(stem).count(dtype)) return true;
    const std::string base = (options_.subfolder.empty() ? "" : options_.subfolder + "/") + stem;
    return std::any_of(std::begin(kSuffixes), std::end(kSuffixes), [&](const auto & s) { return s.first == dtype && source_->contains(base + s.second + backend_->graph_extension()); });
}

std::map<std::string, std::string> ModelContext::other_names(const std::string & stem) const {
    if (backend_->graph_extension() != ".tflite") return {};
    return tflite_files(*source_, options_.subfolder.empty() ? "" : options_.subfolder + "/", stem);
}

bool ModelContext::has_graph(const std::string & stem) const {
    if (!other_names(stem).empty()) return true;
    const std::string base = (options_.subfolder.empty() ? "" : options_.subfolder + "/") + stem;
    return std::any_of(std::begin(kSuffixes), std::end(kSuffixes), [&](const auto & s) { return source_->contains(base + s.second + backend_->graph_extension()); });
}

std::shared_ptr<Model> ModelContext::model(const std::map<std::string, std::string> & graphs, const SessionOptions & options) {
    std::map<std::string, std::shared_ptr<Session>> sessions;
    Hash                                            hash;
    for (const auto & [name, stem] : graphs) {
        const std::string file    = find_graph(stem);
        auto &            session = sessions_[file];
        if (!session) {
            session = backend_->load(*source_, file, options);
            if (backend_->graph_extension() == ".tflite") session = adapt_tflite_graph(session, config_, stem);
        }
        sessions[name] = session;
        add_graph(*source_, file, hash);
    }
    std::string identity;
    for (const uint64_t half : hash.key()) {
        for (int bits = 60; bits >= 0; bits -= 4) identity += "0123456789abcdef"[(half >> bits) & 15];
    }
    return std::make_shared<Model>(std::move(sessions), std::move(identity));
}

} // namespace transformers
