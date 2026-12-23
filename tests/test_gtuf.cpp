// The GTUF container and model directories, without a runtime.
#include "check.h"
#include "files.h"
#include "nlohmann/json.hpp"
#include "transformers/gtuf.h"

#include <algorithm>
#include <cstring>

namespace fs   = std::filesystem;
namespace gtuf = transformers::gtuf;
using json = nlohmann::json;
using namespace transformers;

namespace {

std::string container(const std::string & header, const std::string & body, uint32_t version = 1, uint32_t flags = 0) {
    std::string out(reinterpret_cast<const char *>(gtuf::kMagic), 8);
    const auto  put = [&](uint64_t v, int n) {
        for (int i = 0; i < n; ++i) out.push_back(static_cast<char>(v >> (8 * i)));
    };
    const uint64_t data = (32 + header.size() + gtuf::kAlignment - 1) / gtuf::kAlignment * gtuf::kAlignment;
    put(version, 4);
    put(flags, 4);
    put(header.size(), 8);
    put(data + body.size(), 8);
    out += header;
    out.resize(static_cast<size_t>(data), '\0');
    return out + body;
}

void test_names() {
    for (const char * ok : { "a", "onnx/model.onnx", "..a/b..", "a b/\xe6\xa8\xa1\xe5\x9e\x8b" }) check_file_name(ok);
    for (const char * bad : { "", "/a", "a/", "a//b", ".", "..", "a/../b", "./a", "a\\b", "c:/x", "a\nb" }) {
        CHECK_ERROR(check_file_name(bad), "invalid file name");
    }
}

void test_round_trip() {
    TempDir    tmp;
    const auto repo = tmp.path / "repo";
    write(repo / "config.json", R"({"model_type":"bert","_name_or_path":"org/name"})");
    write(repo / "copy" / "config.json", R"({"model_type":"bert","_name_or_path":"org/name"})");
    write(repo / "empty.txt", "");
    write(repo / fs::u8path("\xe6\xa8\xa1.bin"), std::string(20000, 'x'));
    write(repo / ".git" / "HEAD", "not a part of the model");

    const auto out = repo / "model.gtuf"; // inside the repo: must not pack itself the second time
    for (int i = 0; i < 2; ++i) gtuf::pack(*open_directory(repo), out);
    const auto file   = open_file(out);
    const auto header = gtuf::read_header(*file);
    CHECK(header.files.size() == 4);
    CHECK(header.files.at("config.json").offset == header.files.at("copy/config.json").offset);
    CHECK(gtuf::verify(*file).empty());
    const auto meta = json::parse(header.json)["metadata"];
    CHECK(meta["general.architecture"] == "bert" && meta["general.name"] == "org/name" && !meta.contains("general.formats"));

    const auto source = open_model(out);
    CHECK(source->list().size() == 4);
    CHECK(source->get("empty.txt")->text().empty());
    CHECK(!source->find("nope"));
    CHECK_ERROR(source->get("nope"), "no file 'nope'");
    const auto big = source->get("\xe6\xa8\xa1.bin");
    CHECK(big->region()->offset % gtuf::kAlignment == 0);
    CHECK(std::string(reinterpret_cast<const char *>(big->data()), 20000) == std::string(20000, 'x'));
    char c;
    CHECK_ERROR(big->read(20000, &c, 1), "past the end");
    CHECK_ERROR(big->slice(1, UINT64_MAX), "past the end");

    gtuf::unpack(*source, tmp.path / "back");
    const auto back = open_directory(tmp.path / "back");
    CHECK(back->list().size() == 4);
    for (const auto & f : back->list()) CHECK(back->get(f.name)->text() == source->get(f.name)->text());
    CHECK_ERROR(gtuf::unpack(*source, tmp.path / "back"), "not an empty directory");

    // One flipped bit is found, and a cut file is refused.
    std::string bytes = file->text();
    bytes[static_cast<size_t>(header.files.at("config.json").offset)] ^= 1;
    CHECK(gtuf::verify(*blob_of(bytes)).size() == 2);
    CHECK_ERROR(gtuf::read_header(*blob_of(bytes.substr(0, bytes.size() - 1))), "incomplete download");
    CHECK_ERROR(open_model(repo / "config.json"), "not a model directory, a GTUF file or a .litertlm file");
}

void test_model_formats() {
    TempDir    tmp;
    const auto repo = tmp.path / "repo";
    write(repo / "config.json", "{}");
    fs::create_directories(repo / "onnx");
    fs::copy_file(FIXTURES "/inline.onnx", repo / "onnx" / "model.onnx");
    fs::copy_file(FIXTURES "/inline.onnx", repo / "onnx" / "model_q4.onnx");
    write(repo / "model.tflite", "x");
    gtuf::PackOptions options;
    options.metadata["general.formats"] = "wrong";
    gtuf::pack(*open_directory(repo), tmp.path / "both.gtuf", options);
    const auto formats = [&](const char * name) { return json::parse(gtuf::read_header(*open_file(tmp.path / name)).json)["metadata"]["general.formats"]; };
    CHECK(formats("both.gtuf") == json({ "onnx", "tflite" }));
    fs::remove(repo / "model.tflite");
    gtuf::pack(*open_directory(repo), tmp.path / "one.gtuf");
    CHECK(formats("one.gtuf") == json::array({ "onnx" }));
}

void test_long_header() { // longer than the first read
    json files;
    for (int i = 0; i < 2000; ++i) files["file-" + std::to_string(i)] = { { "offset", 0 }, { "size", 3 }, { "sha256", "" } };
    const auto source = open_gtuf(blob_of(container(json{ { "files", files } }.dump(), "abc")));
    CHECK(source->list().size() == 2000);
    CHECK(source->get("file-1999")->text() == "abc");
}

void test_bad_containers() {
    const auto bad = [](const std::string & header, const char * why) {
        CHECK_ERROR(gtuf::read_header(*blob_of(container(header, std::string(20000, 'x')))), why);
    };
    const std::string ok = R"({"files":{"a":{"offset":0,"size":5}}})";
    CHECK(gtuf::read_header(*blob_of(container(ok, "hello"))).files.size() == 1);
    CHECK_ERROR(gtuf::read_header(*blob_of(container(ok, "hell"))), "out of bounds");
    CHECK_ERROR(gtuf::read_header(*blob_of(container(ok, "hello", 2))), "unsupported version 2");
    CHECK_ERROR(gtuf::read_header(*blob_of(container(ok, "hello", 1, 1))), "unsupported flags");
    CHECK_ERROR(gtuf::read_header(*blob_of("GTUF")), "too short");
    CHECK_ERROR(gtuf::read_header(*blob_of(std::string(100, 'x'))), "bad magic");
    std::string huge = container(ok, "hello");
    std::memset(&huge[16], 0xff, 8);
    CHECK_ERROR(gtuf::read_header(*blob_of(huge)), "bad header length");

    bad("{", "not valid JSON");
    bad("[]", "no files");
    bad(R"({"files":[]})", "no files");
    bad(R"({"files":{"a":3}})", "not an object");
    bad(R"({"files":{"a":{"offset":0}}})", "no valid size");
    bad(R"({"files":{"a":{"offset":-16384,"size":1}}})", "no valid offset");
    bad(R"({"files":{"a":{"offset":0.0,"size":1}}})", "no valid offset");
    bad(R"({"files":{"a":{"offset":1,"size":1}}})", "not aligned");
    bad(R"({"files":{"a":{"offset":16384,"size":18446744073709551615}}})", "out of bounds");
    bad(R"({"files":{"a":{"offset":18446744073709535232,"size":1}}})", "out of bounds");
    bad(R"({"files":{"../a":{"offset":0,"size":1}}})", "invalid file name");
    bad(R"({"files":{"a":{"offset":0,"size":1},"a/b":{"offset":0,"size":1}}})", "inside another file");
    bad(R"({"files":{"a":{"offset":0,"size":1},"a":{"offset":0,"size":2}}})", "duplicate key");
    bad(R"({"files":{"a":{"offset":0,"size":17000},"b":{"offset":16384,"size":1}}})", "overlap");
    bad(R"({"files":{},"x":)" + std::string(100000, '[') + std::string(100000, ']') + "}", "too deeply");
}

void test_dtypes() {
    TempDir tmp;
    for (const char * f : { "config.json", "onnx/model.onnx", "onnx/model_q4.onnx", "onnx/model_q4.onnx_data", "onnx/model_q4.onnx_data_1",
                            "onnx/model_q4f16.onnx", "onnx/model_quantized.onnx", "onnx/embed.onnx", "onnx/notes.onnx.txt" }) {
        write(tmp.path / "repo" / f, std::string(f) == "config.json" ? "{}" : "");
    }
    int               warnings = 0;
    gtuf::PackOptions options;
    options.dtypes = { "q4" };
    options.warn   = [&](const std::string & w) {
        CHECK(w.find("onnx/embed") != std::string::npos);
        ++warnings;
    };
    gtuf::pack(*open_directory(tmp.path / "repo"), tmp.path / "q4.gtuf", options);
    std::string names;
    for (const auto & f : open_model(tmp.path / "q4.gtuf")->list()) names += f.name + " ";
    CHECK(names == "config.json onnx/embed.onnx onnx/model_q4.onnx onnx/model_q4.onnx_data onnx/model_q4.onnx_data_1 onnx/notes.onnx.txt ");
    CHECK(warnings == 1);

    for (const char * f : { "config.json", "model_fp32.tflite", "model_a8w8.tflite", "64.tflite", "64-fp16.tflite", "64-8bits.tflite", "text_model.tflite" }) write(tmp.path / "lite" / f, std::string(f) == "config.json" ? "{}" : "");
    const auto lite = [&](const char * dtype) {
        options.dtypes = { dtype };
        options.warn   = {};
        gtuf::pack(*open_directory(tmp.path / "lite"), tmp.path / "lite.gtuf", options);
        std::string out;
        for (const auto & f : open_model(tmp.path / "lite.gtuf")->list()) out += f.name + " ";
        return out;
    };
    CHECK(lite("fp32") == "64.tflite config.json model_fp32.tflite text_model.tflite ");
    CHECK(lite("q8") == "64-8bits.tflite config.json model_a8w8.tflite model_fp32.tflite text_model.tflite ");
    CHECK(lite("a8w8") == "64-8bits.tflite 64-fp16.tflite 64.tflite config.json model_a8w8.tflite text_model.tflite ");
    options.dtypes = { "q5" };
    CHECK_ERROR(gtuf::pack(*open_directory(tmp.path / "repo"), tmp.path / "x.gtuf", options), "unknown dtype");
}

void test_missing_data() {
    TempDir tmp;
    fs::create_directories(tmp.path / "repo");
    fs::copy_file(FIXTURES "/external.onnx", tmp.path / "repo" / "external.onnx");
    CHECK_ERROR(gtuf::pack(*open_directory(tmp.path / "repo"), tmp.path / "out.gtuf"), "needs 'external.onnx_data'");
    CHECK(!fs::exists(tmp.path / "out.gtuf"));
}

} // namespace

int main() {
    test_names();
    test_round_trip();
    test_model_formats();
    test_long_header();
    test_bad_containers();
    test_dtypes();
    test_missing_data();
    std::puts("ok");
}
