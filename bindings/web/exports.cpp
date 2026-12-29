// The functions that transformers.mjs calls. Each returns null or 0 after a failure, and the
// message is in tfcpp_error(). Strings returned to JavaScript are freed by it.
#include "exports.h"

#include "utils/string.h"

using namespace transformers;
using json = nlohmann::json;

std::string g_error;

namespace {

// A repo whose files are separate JavaScript files.
class FileMapSource final : public ModelSource {
public:
    explicit FileMapSource(std::map<std::string, BlobPtr> files) : files_(std::move(files)) {}

    std::vector<FileEntry> list() const override {
        std::vector<FileEntry> out;
        for (const auto & [name, blob] : files_) out.push_back({ name, blob->size() });
        return out;
    }
    BlobPtr find(const std::string & name) const override {
        const auto it = files_.find(name);
        return it == files_.end() ? nullptr : it->second;
    }

private:
    std::map<std::string, BlobPtr> files_;
};

json describe(const std::vector<ValueInfo> & infos) {
    json out = json::array();
    for (const auto & v : infos) out.push_back({ { "name", v.name }, { "type", dtype_name(v.dtype) }, { "shape", v.shape } });
    return out;
}

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE char * tfcpp_error() {
    return strdup(g_error.c_str());
}

EMSCRIPTEN_KEEPALIVE ModelSourcePtr * tfcpp_open_gtuf(int id, double size) {
    return guarded([&] { return new ModelSourcePtr(open_gtuf(web::make_blob(id, uint64_t(size)))); });
}

// `files` is JSON: [[name, id, size], ...]
EMSCRIPTEN_KEEPALIVE ModelSourcePtr * tfcpp_open_files(const char * files) {
    return guarded([&] {
        std::map<std::string, BlobPtr> map;
        for (const auto & f : json::parse(files)) {
            auto blob = web::make_blob(f.at(1), f.at(2).get<uint64_t>());
            check_file_name(f.at(0));
            map[f.at(0)] = std::move(blob);
        }
        return new ModelSourcePtr(std::make_shared<FileMapSource>(std::move(map)));
    });
}

EMSCRIPTEN_KEEPALIVE void tfcpp_close(ModelSourcePtr * model) {
    delete model;
}

EMSCRIPTEN_KEEPALIVE char * tfcpp_list(ModelSourcePtr * model) {
    return guarded([&] {
        json out = json::array();
        for (const auto & f : (*model)->list()) out.push_back({ { "name", f.name }, { "size", f.size } });
        return strdup(out.dump().c_str());
    });
}

// The contents of a file as text; for JSON files.
EMSCRIPTEN_KEEPALIVE char * tfcpp_text(ModelSourcePtr * model, const char * name) {
    return guarded([&] { return strdup((*model)->get(name)->text().c_str()); });
}

EMSCRIPTEN_KEEPALIVE Session * tfcpp_load(ModelSourcePtr * model, const char * file, const char * options) {
    return guarded([&] {
        const std::string name = file;
        const json        o    = json::parse(options);
        return web::make_backend(ends_with(name, ".tflite") ? ".tflite" : ".onnx", o.value("output_location", "cpu"))->load(**model, name, session_options(o)).release();
    });
}

EMSCRIPTEN_KEEPALIVE char * tfcpp_describe(Session * session) {
    return guarded([&] {
        return strdup(json{ { "inputs", describe(session->inputs()) }, { "outputs", describe(session->outputs()) } }.dump().c_str());
    });
}

// `feeds` is JSON: [[name, id, dtype, shape], ...]; the reply is [[name, id], ...]. The ids that
// are passed in are taken over, and those in the reply belong to the caller.
EMSCRIPTEN_KEEPALIVE char * tfcpp_run(Session * session, const char * feeds) {
    return guarded([&] {
        ValueMap in;
        for (const auto & f : json::parse(feeds)) {
            in[f.at(0)] = web::make_value(f.at(1), static_cast<DType>(f.at(2).get<int>()), f.at(3).get<Shape>());
        }
        json out = json::array();
        for (const auto & [name, value] : session->run(in)) out.push_back({ name, web::release_id(*value) });
        return strdup(out.dump().c_str());
    });
}

EMSCRIPTEN_KEEPALIVE void tfcpp_release(Session * session) {
    delete session;
}

} // extern "C"
