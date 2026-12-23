#include "backend/web/js_objects.h"
#include "backend/web/web_backend.h"
#include "onnx/external_data.h"
#include "onnx/quantization.h"
#include "transformers/error.h"

#include <emscripten.h>

using json = nlohmann::json;

// clang-format off
EM_JS(int, tfcpp_js_has_ort, (), { return Boolean(Module.tfcpp.ort); });
EM_JS(char *, tfcpp_js_ort_version, (), { return stringToNewUTF8(Module.tfcpp.ortVersion()); });
EM_ASYNC_JS(char *, tfcpp_js_fetch, (int id), {
    try {
        await Module.tfcpp.get(id).blob();
        return 0;
    } catch (e) {
        return stringToNewUTF8('!' + (e?.message ?? e));
    }
});
EM_ASYNC_JS(char *, tfcpp_js_create, (const char * model, double size, const char * request), {
    try {
        return stringToNewUTF8(await Module.tfcpp.create(HEAPU8.slice(model, model + size), JSON.parse(UTF8ToString(request))));
    } catch (e) {
        return stringToNewUTF8('!' + (e?.message ?? e));
    }
});
// clang-format on

namespace transformers::web {

namespace {

class OrtWebBackend final : public Backend {
public:
    std::string name() const override { return "onnxruntime-web"; }
    std::string version() const override { return take(tfcpp_js_ort_version(), "onnxruntime-web"); }

    // JavaScript gets the graph without its weights, and the files that hold them. Every file is
    // a slice of its own, so offsets stay as they are in the model.
    std::unique_ptr<Session> load(const ModelSource & source, const std::string & file, const SessionOptions & options) override {
        const auto model = source.get(file);

        std::map<std::string, BlobPtr> data;
        onnx::RewriteOptions           rewrite;
        rewrite.external = [&](const std::string & location) {
            auto & blob = data[location];
            if (!blob) blob = source.get(onnx::data_name(file, location));
            return onnx::Target{ location, 0, blob->size() };
        };
        // onnxruntime-web refuses external data in subgraphs.
        rewrite.read_nested = [&](const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out) {
            onnx::append_range(*source.get(onnx::data_name(file, location)), offset, length, out);
        };
        // All of the model file is needed, so get it at once instead of in many small reads.
        take(tfcpp_js_fetch(file_id(*model)), "cannot read the model");
        // A name that no file of a model can have.
        const std::string self = "::model";
        rewrite.self           = onnx::Target{ self, 0, model->size() };
        const auto rewritten   = onnx::rewrite(*model, rewrite);
        if (rewritten.inline_moved > 0) data[self] = model;

        json request = { { "data", json::array() }, { "providers", providers_json(options) }, { "config", options.config } };
        for (const auto & [location, blob] : data) request["data"].push_back({ { "path", location }, { "id", file_id(*blob) } });

        const std::string reply = take(tfcpp_js_create(rewritten.model.data(), double(rewritten.model.size()), request.dump().c_str()),
                                       "cannot load '" + file + "'");
        return make_session(json::parse(reply), onnx::quantizations(*memory_blob(rewritten.model.data(), rewritten.model.size())));
    }
};

} // namespace

std::shared_ptr<Backend> make_ort_backend() {
    if (!tfcpp_js_has_ort()) throw Error("an .onnx graph needs onnxruntime-web: createRuntime({ ort })");
    return std::make_shared<OrtWebBackend>();
}

} // namespace transformers::web
