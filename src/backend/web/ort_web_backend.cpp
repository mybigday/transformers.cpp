#include "backend/web/js_objects.h"
#include "backend/web/web_backend.h"
#include "onnx/device_graphs.h"
#include "onnx/external_data.h"
#include "onnx/proto.h"
#include "onnx/quantization.h"
#include "onnx/rewrites/last_position_logits.h"
#include "transformers/error.h"

#include <emscripten.h>

#include <algorithm>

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

// The outputs that are likely to be the input of another run: all real numbers but the logits, from which tokens and labels are chosen here.
// `fixed`: only those of a known size.
json fed_back(const Blob & model, bool fixed) {
    onnx::Reader in(model);
    json         out    = json::array();
    const auto   inside = [&](const onnx::Field & f, uint32_t number, const auto & use) {
        onnx::each(in, f.body, f.end, [&](const onnx::Field & v) {
            if (v.number == number) use(v);
        });
    };
    onnx::each(in, 0, in.size(), [&](const onnx::Field & graph) {
        if (graph.number != 7 || graph.wire != 2) return;
        inside(graph, 12, [&](const onnx::Field & output) {
            const onnx::Info    info = onnx::read_info(in, output);
            const std::string & name = info.name;
            if (fixed && (!info.known || std::count(info.shape.begin(), info.shape.end(), -1))) return;
            inside(output, 2, [&](const onnx::Field & type) {
                inside(type, 1, [&](const onnx::Field & tensor) {
                    inside(tensor, 1, [&](const onnx::Field & element) {
                        const auto dtype = static_cast<DType>(element.value);
                        if ((dtype == DType::f32 || dtype == DType::f16) && name.find("logits") == std::string::npos) out.push_back({ { "name", name }, { "half", dtype == DType::f16 } });
                    });
                });
            });
        });
    });
    return out;
}

// Session::gather() with a small graph for each type and axis, which are made when they are needed.
Gather gather_with(const json & providers) {
    auto sessions = std::make_shared<std::map<std::pair<DType, size_t>, std::unique_ptr<Session>>>();
    return [sessions, providers](const ValuePtr & from, size_t axis, const std::vector<int64_t> & places) {
        auto & session = (*sessions)[{ from->dtype(), axis }];
        if (!session) {
            const std::string model   = onnx::gather_graph(from->dtype(), axis);
            const json        request = { { "data", json::array() }, { "providers", providers }, { "config", json::object() }, { "output_location", "auto" }, { "fed_back", { { { "name", "y" }, { "half", false } } } } };
            session = make_session(json::parse(take(tfcpp_js_create(model.data(), double(model.size()), request.dump().c_str()), "cannot select parts of a tensor")), {});
        }
        return session->run({ { "x", from }, { "places", make_value(Tensor::from<int32_t>(DType::i32, { static_cast<int64_t>(places.size()) }, { places.begin(), places.end() })) } }, {}).at("y");
    };
}

class OrtWebBackend final : public Backend {
public:
    explicit OrtWebBackend(std::string output_location) : output_location_(std::move(output_location)) {
        if (output_location_ != "auto" && output_location_ != "cpu" && output_location_ != "gpu-buffer" && output_location_ != "ml-tensor") throw Error("the location of outputs is 'cpu', 'gpu-buffer' or 'ml-tensor', not '" + output_location_ + "'");
    }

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
        auto rewritten         = onnx::rewrite(*model, rewrite);
        if (rewritten.inline_moved > 0) data[self] = model;
        std::string last = options.last_position_of;
        if (!last.empty()) {
            auto changed = onnx::keep_last_position(*memory_blob(rewritten.model.data(), rewritten.model.size()), last);
            if (changed) rewritten.model = std::move(*changed);
            else last.clear();
        }

        json request = { { "data", json::array() }, { "providers", providers_json(options) }, { "config", options.config }, { "output_location", output_location_ } };
        const std::string provider = options.providers.empty() ? "" : options.providers[0].name;
        // WebNN runs only what has a known size. The CPU makes the rest, and would have to copy it to WebNN and back.
        if (output_location_ == "auto") request["fed_back"] = fed_back(*memory_blob(rewritten.model.data(), rewritten.model.size()), provider == "webnn");
        // For onnxruntime-node, which cannot read from the GPU itself
        for (const DType t : { DType::f32, DType::f16, DType::i32, DType::u32, DType::i64, DType::u64, DType::u8, DType::i8, DType::boolean }) {
            const std::string copy = onnx::copy_graph(t);
            request["copies"][std::to_string(static_cast<int>(t))] = std::vector<uint8_t>(copy.begin(), copy.end());
        }
        for (const auto & [location, blob] : data) request["data"].push_back({ { "path", location }, { "id", file_id(*blob) } });

        const std::string reply = take(tfcpp_js_create(rewritten.model.data(), double(rewritten.model.size()), request.dump().c_str()),
                                       "cannot load '" + file + "'");
        json info = json::parse(reply);
        for (auto & output : info.at("outputs")) {
            if (output.at("name") == last && output.at("shape").size() == 3) output.at("shape")[1] = 1;
        }
        return make_session(info, onnx::quantizations(*memory_blob(rewritten.model.data(), rewritten.model.size())), {}, provider == "webgpu" ? gather_with(request["providers"]) : nullptr);
    }

private:
    std::string output_location_;
};

} // namespace

std::shared_ptr<Backend> make_ort_backend(const std::string & output_location) {
    if (!tfcpp_js_has_ort()) throw Error("an .onnx graph needs onnxruntime-web: createRuntime({ ort })");
    return std::make_shared<OrtWebBackend>(output_location);
}

} // namespace transformers::web
