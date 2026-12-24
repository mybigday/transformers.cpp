// Loads every fixture through every kind of source and compares the results.
#include "check.h"
#include "onnx/quantization.h"
#include "onnx/rewrites/linear_attention_fusion.h"
#include "onnx/rewrites/matmul_accuracy_level.h"
#include "ort_library.h"
#include "transformers/gtuf.h"
#include "transformers/optimize.h"
#include "transformers/ort.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <map>

namespace fs = std::filesystem;
using namespace transformers;

namespace {

// A source whose files are only in memory.
class MemorySource final : public ModelSource {
public:
    explicit MemorySource(const ModelSource & from) {
        for (const auto & f : from.list()) {
            auto text      = std::make_shared<std::string>(from.get(f.name)->text());
            files_[f.name] = memory_blob(text->data(), text->size(), text);
        }
    }
    std::vector<FileEntry> list() const override { return {}; }
    BlobPtr                find(const std::string & name) const override {
        const auto it = files_.find(name);
        return it == files_.end() ? nullptr : it->second;
    }

private:
    std::map<std::string, BlobPtr> files_;
};

void check_model(Backend & backend, const ModelSource & source, const std::string & file) {
    const auto session = backend.load(source, file);
    CHECK(session->inputs().size() == 1 && session->inputs()[0].name == "ids");
    CHECK(session->inputs()[0].dtype == DType::i64 && session->inputs()[0].shape == Shape{ -1 });

    const auto ids = make_value(Tensor::from<int64_t>(DType::i64, { 3 }, { 0, 63, 7 }));
    const auto y   = session->run({ { "ids", ids } }).at("y");
    CHECK(y->dtype() == DType::f32 && (y->shape() == Shape{ 3, 32 }));
    const Tensor t = y->to_cpu();
    for (int j = 0; j < 32; ++j) {
        CHECK(t.as<float>()[j] == j && t.as<float>()[32 + j] == 6300 + j && t.as<float>()[64 + j] == 700 + j);
    }
}

// The same results with other operators
void check_faster(Backend & backend, const ModelSource & fixtures, const std::filesystem::path & dir) {
    const auto original = fixtures.get("delta.onnx");
    const auto count    = [](const std::string & model, const std::string & type) {
        size_t n = 0;
        for (size_t at = 0; (at = model.find(type, at)) != std::string::npos; at += type.size()) ++n;
        return n;
    };
    const auto fused = onnx::fuse_linear_attention(*original), rounded = onnx::set_accuracy_level(*original, 4);
    CHECK(fused && rounded && !onnx::set_accuracy_level(*original, 0));
    CHECK(count(original->text(), "\"\x04Scan") == 4 && count(*fused, "\"\x04Scan") == 1 && count(*fused, "\"\x0fLinearAttention") == 3);
    CHECK(count(*rounded, "\"\x04Scan") == 4 && count(*rounded, "accuracy_level") == 1);
    CHECK(!onnx::rounds_by_range(*original));

    std::ofstream(dir / "fused.onnx", std::ios::binary) << *fused;
    std::ofstream(dir / "rounded.onnx", std::ios::binary) << *rounded;
    const auto changed = open_model(dir);
    const auto a = backend.load(fixtures, "delta.onnx"), b = backend.load(*changed, "fused.onnx"), c = backend.load(*changed, "rounded.onnx");
    for (const int64_t length : { 1, 7 }) {
        ValueMap in;
        uint32_t seed = 1;
        for (const auto & info : a->inputs()) {
            Shape shape = info.shape;
            for (size_t d = 0; d < shape.size(); ++d) shape[d] = shape[d] < 0 ? (d == 0 ? 2 : length) : shape[d];
            Tensor x(info.dtype, shape);
            if (info.dtype == DType::boolean) x.as<uint8_t>()[0] = length == 1;
            else for (size_t i = 0; i < x.count(); ++i) x.as<float>()[i] = static_cast<float>((seed = seed * 1103515245 + 12345) >> 16 & 1023) / 1024.0f - (info.name == "g" ? 1.0f : 0.5f);
            in[info.name] = make_value(x);
        }
        const auto x = a->run(in), y = b->run(in), z = c->run(in);
        for (const auto & [name, value] : x) {
            const Tensor t = value->to_cpu(), u = y.at(name)->to_cpu(), v = z.at(name)->to_cpu();
            CHECK(t.shape() == u.shape() && t.shape() == v.shape());
            for (size_t i = 0; i < t.count(); ++i) CHECK(std::abs(t.as<float>()[i] - u.as<float>()[i]) < 1e-5f && std::abs(t.as<float>()[i] - v.as<float>()[i]) < 0.1f);
        }
    }
}

// One transposition of the token embeddings for both branches gives the same logits as one in each.
void check_transposed(Backend & backend, const std::filesystem::path & dir) {
    std::filesystem::create_directories(dir);
    std::filesystem::copy_file(FIXTURES "/merged.graph", dir / "merged.onnx");
    std::ofstream(dir / "tied.onnx_data", std::ios::binary) << tied_data();
    const auto     source = open_model(dir);
    SessionOptions plain;
    plain.fuse_operators = false;
    const auto a = backend.load(*source, "merged.onnx", plain), b = backend.load(*source, "merged.onnx");
    for (const bool yes : { true, false }) {
        ValueMap in{ { "ids", make_value(Tensor::from<int64_t>(DType::i64, { 1, 4 }, { 0, 4999, 63, 7 })) } };
        Tensor t(DType::boolean, {});
        t.as<uint8_t>()[0] = yes;
        in["yes"]          = make_value(t);
        const Tensor x = a->run(in).at("logits")->to_cpu(), y = b->run(in).at("logits")->to_cpu();
        CHECK((x.shape() == Shape{ 1, 4, 5000 }) && x.shape() == y.shape());
        for (size_t i = 0; i < x.count(); ++i) CHECK(std::abs(x.as<float>()[i] - y.as<float>()[i]) <= 1e-5f * std::max(1.0f, std::abs(x.as<float>()[i])));
    }
}

// The logits with 8 bits are close to those before.
void check_optimized(Backend & backend, const std::filesystem::path & dir) {
    const auto repo = dir / "head";
    std::filesystem::create_directories(repo);
    for (const std::string name : { "tied", "untied" }) std::filesystem::copy_file(FIXTURES "/" + name + ".graph", repo / (name + ".onnx"));
    std::ofstream(repo / "tied.onnx_data", std::ios::binary) << tied_data();
    const auto before = open_model(repo);
    gtuf::unpack(*optimize(before), dir / "optimized");
    const auto after = open_model(dir / "optimized");
    for (const char * name : { "tied.onnx", "untied.onnx" }) {
        const auto a = backend.load(*before, name), b = backend.load(*after, name);
        for (const bool yes : { true, false }) {
            ValueMap in{ { "ids", make_value(Tensor::from<int64_t>(DType::i64, { 1, 4 }, { 0, 4999, 63, 7 })) } };
            if (a->inputs().size() == 2) {
                Tensor t(DType::boolean, {});
                t.as<uint8_t>()[0] = yes;
                in["yes"]          = make_value(t);
            }
            const Tensor x = a->run(in).at("logits")->to_cpu(), y = b->run(in).at("logits")->to_cpu();
            CHECK((x.shape() == Shape{ 1, 4, 5000 }) && x.shape() == y.shape());
            float most = 0, off = 0;
            for (size_t i = 0; i < x.count(); ++i) {
                most = std::max(most, std::abs(x.as<float>()[i]));
                off  = std::max(off, std::abs(x.as<float>()[i] - y.as<float>()[i]));
            }
            CHECK(most > 1 && off < 0.03f * most && off > 0);
        }
    }
}

// What was compiled is written into a file when the provider would not find one.
void check_context_dir(Backend & backend, const ModelSource & dir, const ModelSource & packed, const fs::path & tmp) {
    SessionOptions options;
    options.context_dir = tmp / fs::u8path("\xe6\xa8\xa1") / "contexts"; // which is not there yet
    const auto load     = [&](const ModelSource & source) { CHECK_ERROR(backend.load(source, "context.onnx", options), "EPContext"); };
    const auto files    = [&] {
        std::vector<fs::path> out;
        if (fs::exists(options.context_dir)) {
            for (const auto & entry : fs::directory_iterator(options.context_dir)) out.push_back(entry.path());
        }
        return out;
    };
    load(dir);
    CHECK(files().empty()); // it is next to the graph already
    load(packed);
    CHECK(files().size() == 1);
    const fs::path    file = files().at(0);
    const std::string all  = dir.get("context.bin")->text();
    CHECK(open_file(file)->text() == all);

    const auto old = fs::last_write_time(file) - std::chrono::hours(1);
    fs::last_write_time(file, old);
    load(packed);
    CHECK(files().size() == 1 && fs::last_write_time(file) == old); // not written again
    for (const std::string & broken : { std::string(), all.substr(1), std::string(all.size(), '\0') }) {
        std::ofstream(file, std::ios::binary | std::ios::trunc) << broken;
        load(packed);
        CHECK(files().size() == 1 && open_file(file)->text() == all);
    }
    std::ofstream(tmp / "no directory") << "x";
    options.context_dir = tmp / "no directory";
    CHECK_ERROR(backend.load(packed, "context.onnx", options), "cannot write a file of the model into");
}

} // namespace

int main() {
    std::shared_ptr<Backend> backend;
    try {
        backend = make_ort_backend(ort_library());
    } catch (const Error & e) {
        std::printf("skipped: %s\n", e.what());
        return 77;
    }
    std::printf("ONNX Runtime %s\n", backend->version().c_str());

    TempDir    tmp;
    fs::create_directories(tmp.path / "faster");
    check_faster(*backend, *open_model(FIXTURES), tmp.path / "faster");
    check_transposed(*backend, tmp.path / "transposed");
    check_optimized(*backend, tmp.path);
    const auto dir  = open_directory(FIXTURES);
    const auto path = tmp.path / fs::u8path("\xe6\xa8\xa1\xe5\x9e\x8b.gtuf"); // not ASCII, on purpose
    gtuf::pack(*dir, path);
    const auto         packed = open_model(path);
    const MemorySource memory(*dir);

    for (const char * file : { "inline.onnx", "typed.onnx", "external.onnx", "subgraph.onnx" }) {
        check_model(*backend, *dir, file);
        check_model(*backend, *packed, file);
        check_model(*backend, memory, file);
    }
    // Compiled for a provider that is not here. ONNX Runtime says so only after it has read the whole graph.
    for (const ModelSource * source : std::initializer_list<const ModelSource *>{ dir.get(), packed.get(), &memory }) CHECK_ERROR(backend->load(*source, "context.onnx"), "EPContext");
    check_context_dir(*backend, *dir, *packed, tmp.path);
    for (const ModelSource * source : std::initializer_list<const ModelSource *>{ dir.get(), packed.get(), &memory }) {
        const auto   session = backend->load(*source, "scales.onnx");
        const auto & info    = session->input_info("a");
        CHECK(info.dtype == DType::u16 && (info.quantization == Quantization{ 0.25f, 40000 }));
        CHECK((session->outputs()[1].quantization == Quantization{ 0.5f, -3 }) && !session->input_info("e").quantization);
    }

#ifndef _WIN32
    // The layout of the Hugging Face cache: links to blobs that have other names.
    const auto blobs = tmp.path / "blobs", snapshot = tmp.path / "snapshot" / "onnx";
    fs::create_directories(blobs);
    fs::create_directories(snapshot);
    fs::copy_file(FIXTURES "/external.onnx", blobs / "aaa");
    fs::copy_file(FIXTURES "/external.onnx_data", blobs / "bbb");
    fs::create_symlink("../../blobs/aaa", snapshot / "external.onnx");
    fs::create_symlink("../../blobs/bbb", snapshot / "external.onnx_data");
    check_model(*backend, *open_directory(tmp.path / "snapshot"), "onnx/external.onnx");
#endif

    // A model cannot reach files outside its repo.
    {
        std::string bytes = open_file(FIXTURES "/external.onnx")->text();
        for (size_t at; (at = bytes.find("external.onnx_data")) != std::string::npos;) bytes.replace(at, 18, "../../outside.bin_");
        fs::create_directories(tmp.path / "jail" / "onnx");
        std::ofstream(tmp.path / "jail" / "onnx" / "bad.onnx", std::ios::binary) << bytes;
        fs::copy_file(FIXTURES "/external.onnx_data", tmp.path / "outside.bin_");
        CHECK_ERROR(backend->load(*open_directory(tmp.path / "jail"), "onnx/bad.onnx"), "outside.bin_");
    }

    // A value outlives its session, and feeds another one.
    ValuePtr y;
    {
        const auto session = backend->load(*packed, "inline.onnx");
        y = session->run({ { "ids", make_value(Tensor::from<int64_t>(DType::i64, { 1 }, { 5 })) } }, { "y" }).at("y");
        CHECK_ERROR(session->run({}), "inference failed");
        CHECK_ERROR(session->run({ { "ids", y } }), "inference failed");
        CHECK_ERROR(session->run({ { "ids", nullptr } }), "is null");
    }
    CHECK(y->to_cpu().as<float>()[1] == 501);
    CHECK_ERROR(backend->load(*packed, "nope.onnx"), "no file 'nope.onnx'");
    CHECK_ERROR(backend->load(*packed, "external.onnx_data"), "");
    std::puts("ok");
}
