#include "backend/web/js_objects.h"
#include "backend/web/web_backend.h"
#include "tflite/open_shapes.h"
#include "tflite/operators.h"
#include "tflite/quantization.h"
#include "transformers/error.h"

#include <emscripten.h>

#include <algorithm>

using json = nlohmann::json;

// clang-format off
EM_JS(int, tfcpp_js_has_litert, (), { return Boolean(Module.tfcpp.litert); });
EM_JS(int, tfcpp_js_file, (const char * data, double size), { return Module.tfcpp.file(HEAPU8.slice(data, data + size)); });
EM_ASYNC_JS(char *, tfcpp_js_create_litert, (int id, const char * request), {
    try {
        return stringToNewUTF8(await Module.tfcpp.createLiteRt(id, JSON.parse(UTF8ToString(request))));
    } catch (e) {
        return stringToNewUTF8('!' + (e?.message ?? e));
    }
});
// clang-format on

namespace transformers::web {

namespace {

class LiteRtJsBackend final : public Backend {
public:
    std::string name() const override { return "LiteRT.js"; }
    std::string version() const override { return "unknown"; } // LiteRT.js does not tell it
    std::string graph_extension() const override { return ".tflite"; }

    std::unique_ptr<Session> load(const ModelSource & source, const std::string & file, const SessionOptions & options) override {
        const BlobPtr     model   = source.get(file);
        const json        request = { { "providers", providers_json(options) }, { "threads", options.intra_op_threads } };
        const std::string what = "cannot load '" + file + "'";
        std::string       bytes; // read only when it is needed, as it can be large
        const auto        read = [&] {
            if (bytes.empty()) bytes = model->text();
            return memory_blob(bytes.data(), bytes.size());
        };
        // LiteRT.js finds out in the first run only.
        const auto explain = [model, what] {
            const std::string all = model->text();
            tflite::refuse_tensorflow(tflite::custom_operators(*memory_blob(all.data(), all.size())), what);
        };
        json info;
        try {
            info = json::parse(take(tfcpp_js_create_litert(file_id(*model), request.dump().c_str()), what));
        } catch (const Error &) {
            explain();
            throw;
        }
        const auto open = [](const json & v) {
            const auto shape = v.at("shape").get<Shape>();
            return std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d < 0; });
        };
        if (std::any_of(info.at("inputs").begin(), info.at("inputs").end(), open)) {
            Handle(info.at("id").get<int>()); // frees it
            read();
            tflite::close_shapes(bytes);
            const Handle closed(tfcpp_js_file(bytes.data(), double(bytes.size())));
            info = json::parse(take(tfcpp_js_create_litert(closed.id(), request.dump().c_str()), what));
        }
        // LiteRT.js does not tell the scales, and few graphs have them.
        const auto small = [](const json & v) {
            const auto t = static_cast<DType>(v.at("dtype").get<int>());
            return t == DType::i8 || t == DType::u8 || t == DType::i16 || t == DType::u16;
        };
        const auto quantized = [&](const json & infos) { return std::any_of(infos.begin(), infos.end(), small); };
        const bool any       = quantized(info.at("inputs")) || quantized(info.at("outputs"));
        return make_session(info, any ? tflite::quantizations(*read()) : std::map<std::string, Quantization>(), explain);
    }
};

} // namespace

std::shared_ptr<Backend> make_litert_backend() {
    if (!tfcpp_js_has_litert()) throw Error("a .tflite graph needs LiteRT.js: createRuntime({ litert })");
    return std::make_shared<LiteRtJsBackend>();
}

} // namespace transformers::web
