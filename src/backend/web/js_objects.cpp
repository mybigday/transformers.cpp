#include "backend/web/js_objects.h"

#include "transformers/error.h"
#include "transformers/stop.h"

#include <emscripten.h>

#include <cstdlib>

using json = nlohmann::json;

// clang-format off
EM_JS(void, tfcpp_js_free, (int id), { Module.tfcpp.free(id); });
EM_JS(int, tfcpp_js_dup, (int id), { return Module.tfcpp.add(Module.tfcpp.get(id)); });
EM_JS(int, tfcpp_js_slice, (int id, double offset, double size), {
    return Module.tfcpp.add(Module.tfcpp.get(id).slice(offset, size));
});
EM_JS(int, tfcpp_js_tensor, (int dtype, const char * dims, const void * data, double bytes), {
    return Module.tfcpp.tensor(dtype, JSON.parse(UTF8ToString(dims)), HEAPU8.slice(data, data + bytes));
});

// The asynchronous functions never throw into WebAssembly: they return "!message" on failure.
EM_ASYNC_JS(char *, tfcpp_js_read, (int id, double offset, void * dst, double n), {
    try {
        const bytes = await Module.tfcpp.get(id).read(offset, n);
        if (bytes.length !== n) throw new Error(`got ${bytes.length} bytes instead of ${n}`);
        HEAPU8.set(bytes, dst);
        return 0;
    } catch (e) {
        return stringToNewUTF8('!' + (e?.message ?? e));
    }
});
EM_ASYNC_JS(char *, tfcpp_js_run, (int session, const char * request), {
    try {
        return stringToNewUTF8(await Module.tfcpp.run(session, JSON.parse(UTF8ToString(request))));
    } catch (e) {
        return stringToNewUTF8('!' + (e?.message ?? e));
    }
});
EM_ASYNC_JS(char *, tfcpp_js_download, (int id, void * dst, double n), {
    try {
        const bytes = await Module.tfcpp.download(id);
        if (bytes.length !== n) throw new Error(`tensor has ${bytes.length} bytes instead of ${n}`);
        HEAPU8.set(bytes, dst);
        return 0;
    } catch (e) {
        return stringToNewUTF8('!' + (e?.message ?? e));
    }
});
// clang-format on

namespace transformers {

// There are no files that the library can open by path.
BlobPtr open_file(const std::filesystem::path & path) {
    throw Error("cannot open " + path.u8string() + ": the Web build has no file system");
}

namespace web {

std::string take(char * text, const std::string & what) {
    if (!text) return {};
    std::string s(text);
    std::free(text);
    if (!s.empty() && s[0] == '!') throw Error(what + ": " + s.substr(1));
    return s;
}

Handle::~Handle() {
    tfcpp_js_free(id_);
}

namespace {

class WebBlob final : public Blob {
public:
    WebBlob(int id, uint64_t size) : handle_(id), size_(size) {}

    uint64_t size() const override { return size_; }

    void read(uint64_t offset, void * dst, size_t n) const override {
        check(offset, n);
        if (n) take(tfcpp_js_read(handle_.id(), double(offset), dst, double(n)), "cannot read the model");
    }

    BlobPtr slice(uint64_t offset, uint64_t n) const override {
        check(offset, n);
        return std::make_shared<WebBlob>(tfcpp_js_slice(handle_.id(), double(offset), double(n)), n);
    }

    int id() const { return handle_.id(); }

private:
    void check(uint64_t offset, uint64_t n) const {
        if (offset > size_ || n > size_ - offset) throw Error("read past the end of the model file");
    }

    Handle   handle_;
    uint64_t size_;
};

class WebValue final : public Value {
public:
    WebValue(int id, DType dtype, Shape shape, bool on_device, std::shared_ptr<const Handle> session)
        : session_(std::move(session)), handle_(id), dtype_(dtype), shape_(std::move(shape)), on_device_(on_device) {}

    DType dtype() const override { return dtype_; }
    Shape shape() const override { return shape_; }
    bool  on_cpu() const override { return !on_device_; }

    Tensor to_cpu() const override {
        Tensor t(dtype_, shape_);
        take(tfcpp_js_download(handle_.id(), t.data(), double(t.bytes())), "cannot read a tensor");
        return t;
    }

    int id() const { return handle_.id(); }

private:
    std::shared_ptr<const Handle> session_; // released after its tensors
    Handle handle_;
    DType  dtype_;
    Shape  shape_;
    bool   on_device_;
};

std::vector<ValueInfo> describe(const json & infos) {
    std::vector<ValueInfo> out;
    for (const auto & info : infos) {
        ValueInfo v;
        v.name  = info.at("name");
        v.dtype = static_cast<DType>(info.at("dtype").get<int>());
        v.shape = info.at("shape").get<Shape>();
        out.push_back(std::move(v));
    }
    return out;
}

class WebSession final : public Session {
public:
    WebSession(const json & info, const std::map<std::string, Quantization> & quantizations, std::function<void()> explain, Gather gather)
        : handle_(std::make_shared<Handle>(info.at("id").get<int>())), inputs_(describe(info.at("inputs"))), outputs_(describe(info.at("outputs"))), explain_(std::move(explain)), gather_(std::move(gather)) {
        for (auto * infos : { &inputs_, &outputs_ }) {
            for (auto & v : *infos) {
                if (const auto it = quantizations.find(v.name); it != quantizations.end()) v.quantization = it->second;
            }
        }
    }

    const std::vector<ValueInfo> & inputs() const override { return inputs_; }
    const std::vector<ValueInfo> & outputs() const override { return outputs_; }

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted) override {
        throw_if_stopped(); // a graph that runs cannot be ended
        json                                 request = { { "feeds", json::object() }, { "wanted", wanted } };
        std::vector<std::unique_ptr<Handle>> ids; // until the run is over
        for (const auto & [name, value] : feeds) {
            if (!value) throw Error("input '" + name + "' is null");
            ids.push_back(std::make_unique<Handle>(release_id(*value)));
            request["feeds"][name] = ids.back()->id();
        }
        std::string reply;
        try {
            reply = take(tfcpp_js_run(handle_->id(), request.dump().c_str()), "inference failed");
        } catch (const Error &) {
            if (explain_) explain_();
            throw;
        }
        ValueMap out;
        for (const auto & v : json::parse(reply)) {
            out[v.at("name")] = make_value(v.at("id"), static_cast<DType>(v.at("dtype").get<int>()), v.at("shape").get<Shape>(), v.at("on_device").get<bool>(), handle_);
        }
        return out;
    }

    ValuePtr gather(const ValuePtr & from, size_t axis, const std::vector<int64_t> & places, const ValuePtr & to) override {
        return gather_ && !from->on_cpu() && !to ? gather_(from, axis, places) : nullptr;
    }

private:
    std::shared_ptr<const Handle> handle_;
    std::vector<ValueInfo> inputs_;
    std::vector<ValueInfo> outputs_;
    std::function<void()>  explain_;
    Gather                 gather_;
};

} // namespace

BlobPtr make_blob(int id, uint64_t size) {
    return std::make_shared<WebBlob>(id, size);
}

ValuePtr make_value(int id, DType dtype, Shape shape, bool on_device, std::shared_ptr<const Handle> session) {
    return std::make_shared<WebValue>(id, dtype, std::move(shape), on_device, std::move(session));
}

int release_id(const Value & value) {
    if (const auto * web = dynamic_cast<const WebValue *>(&value)) return tfcpp_js_dup(web->id());
    const Tensor t = value.to_cpu();
    return tfcpp_js_tensor(int(t.dtype()), json(t.shape()).dump().c_str(), t.data(), double(t.bytes()));
}

int file_id(const Blob & blob) {
    const auto * web = dynamic_cast<const WebBlob *>(&blob);
    if (!web) throw Error("the model is not a JavaScript file");
    return web->id();
}

std::unique_ptr<Session> make_session(const json & info, const std::map<std::string, Quantization> & quantizations, std::function<void()> explain, Gather gather) {
    return std::make_unique<WebSession>(info, quantizations, std::move(explain), std::move(gather));
}

json providers_json(const SessionOptions & options) {
    json out = json::array();
    for (const auto & ep : options.providers) out.push_back({ { "name", ep.name }, { "options", ep.options } });
    return out;
}

} // namespace web
} // namespace transformers
