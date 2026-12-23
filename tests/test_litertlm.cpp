// Files of LiteRT-LM and LiteRT, and what they need, without a runtime.
#include "check.h"
#include "files.h"
#include "nlohmann/json.hpp"
#include "tflite/cache_length.h"
#include "tflite/external_weights.h"
#include "tflite/open_shapes.h"
#include "tflite/operators.h"
#include "tflite/quantization.h"
#include "utils/inflate.h"

#include <algorithm>
#include <random>

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace transformers;

namespace {

void test_inflate() {
    const std::string text   = "abcabcabcabcabc, abcabc";
    const std::string stored("\x78\x01\x01\x17\x00\xe8\xff\x61\x62\x63\x61\x62\x63\x61\x62\x63\x61\x62\x63\x61\x62\x63\x2c\x20\x61\x62\x63\x61\x62\x63\x66\x33\x08\x57", 34);
    const std::string fixed("\x78\x01\x4b\x4c\x4a\x4e\x44\x42\x3a\x0a\x10\x1a\x00\x66\x33\x08\x57", 17);
    for (const auto & packed : { stored, fixed }) {
        CHECK(inflate(packed.data(), packed.size(), text.size()) == text);
        CHECK_ERROR(inflate(packed.data(), packed.size(), text.size() - 1), "wrong size");
        CHECK_ERROR(inflate(packed.data(), packed.size(), text.size() + 1), "wrong size");
        for (size_t n = 0; n < packed.size(); ++n) CHECK_ERROR(inflate(packed.data(), n, text.size()), "cannot unpack");
        std::string bad = packed;
        bad.back()      = static_cast<char>(bad.back() + 1);
        CHECK_ERROR(inflate(bad.data(), bad.size(), text.size()), "wrong checksum");
    }
}

void test_litertlm() {
    const fs::path path   = fs::u8path(FIXTURES "/litert/tiny.litertlm");
    const auto     source = open_model(path);
    const auto     config = json::parse(source->get("config.json")->text()), generation = json::parse(source->get("generation_config.json")->text());
    CHECK(config == json({ { "model_type", "qwen3" }, { "architectures", json::array({ "Qwen3ForCausalLM" }) } }));
    CHECK(generation["eos_token_id"] == json::array({ 23, 5 }) && generation["top_k"] == 20 && generation["top_p"] == 0.5 && generation["temperature"] == 0.75 && generation["do_sample"] == true);
    CHECK(json::parse(source->get("tokenizer_config.json")->text()) == json({ { "eos_token", "<end>" }, { "bos_token", "<s>" } }));
    CHECK(json::parse(source->get("tokenizer.json")->text())["model"]["vocab"]["b"] == 1);
    CHECK(source->get("chat_template.jinja")->text().find("<m>") != std::string::npos);
    CHECK(!source->find("model.onnx") && !source->find("other.tflite"));

    // The weights are read from where they are in the container.
    const auto model = source->get("model.tflite"), weights = source->get("model.tflite_weights");
    CHECK(tflite::weight_files(*model) == std::vector<std::string>{ "tflite_weights" });
    const auto region = weights->region();
    CHECK(region && region->path == path && region->size == weights->size());
    const std::string placed = tflite::place_weights(*model, [&](const std::string &) { return *region; });
    CHECK(tflite::weight_files(*blob_of(placed)) == std::vector<std::string>{ fs::absolute(path).u8string() });
    FileRegion small = *region;
    small.size       = 100;
    CHECK_ERROR(tflite::place_weights(*model, [&](const std::string &) { return small; }), "past the end");

    // The open length of the cache is left out of shapes, and only when nothing else depends on it.
    constexpr int64_t kOpen = 1201;
    std::string       open = model->text();
    CHECK(tflite::free_length(open, kOpen) && open.size() == model->size() && open != model->text());
    CHECK(tflite::custom_operators(*model).empty());
    const std::string freed = open;
    CHECK(tflite::free_length(open, kOpen) && open == freed); // there is none left
    for (const int64_t used : { 1, 2, 4 }) CHECK(!tflite::free_length(open, used) && open == freed); // sizes of other constants
    std::string compiled = open_file(fs::u8path(FIXTURES "/litert/tiny_dispatch.tflite"))->text();
    CHECK(tflite::custom_operators(*blob_of(compiled)) == std::vector<std::string>{ "DISPATCH_OP" });
    CHECK(!tflite::free_length(compiled, kOpen) && !tflite::free_length(compiled, 1303) && tflite::free_length(compiled, 1409)); // in options, a real number, nowhere

    // A SentencePiece model becomes a tokenizer.json, and the template begins with the first token.
    const auto other = open_model(fs::u8path(FIXTURES "/litert/tiny_embedder.litertlm"));
    const auto words = json::parse(other->get("tokenizer.json")->text());
    CHECK(words["model"]["merges"] == json::parse(R"([["\n\n","\n"],["\n","\n\n"],["\n","\n"],["a","b"],["\u2581","a"],["\u2581a","b"],["\u2581","ab"],["ab","ab"]])"));
    CHECK(words["model"]["byte_fallback"] == true && words["model"]["unk_token"] == "<unk>" && words["model"]["vocab"].size() == 24);
    CHECK(words["added_tokens"].size() == 4 && words["added_tokens"][2]["special"] == true && words["added_tokens"][3]["content"] == "<b>" && words["added_tokens"][3]["special"] == false);
    CHECK(other->get("chat_template.jinja")->text().rfind("{{ bos_token }}", 0) == 0 && json::parse(other->get("generation_config.json")->text())["eos_token_id"] == json::array({ 2 }));
    CHECK(other->get("tflite_weights:tf_lite_embedder")->region()->offset == other->get("embed_tokens.tflite_weights")->region()->offset);
    CHECK(!other->find("tflite_weights:tf_lite_aux"));

    std::mt19937      random(3);
    const std::string file = open_file(path)->text(), pieces = open_file(fs::u8path(FIXTURES "/litert/tiny_embedder.litertlm"))->text(), graph = model->text();
    CHECK_ERROR(open_litertlm(blob_of(file.substr(0, 20))), "no header");
    CHECK_ERROR(open_litertlm(blob_of("LITERTLM\x02" + file.substr(9))), "version 2");
    const auto damage = [&](std::string bad, size_t most) {
        for (int k = 0; k < 3; ++k) bad[random() % std::min(most, bad.size())] = static_cast<char>(random());
        return bad;
    };
    for (int i = 0; i < 3000; ++i) {
        try {
            const auto bad = open_litertlm(blob_of(damage(file, i % 2 ? 1500 : 40000)));
            for (const auto & f : bad->list()) bad->get(f.name);
        } catch (const Error &) {
        }
        try {
            open_litertlm(blob_of(damage(pieces, 34000)))->find("tokenizer.json");
        } catch (const Error &) {
        }
        try {
            tflite::place_weights(*blob_of(damage(graph, graph.size())), [&](const std::string &) { return *region; });
        } catch (const Error &) {
        }
        try {
            std::string bad = damage(graph, graph.size());
            tflite::custom_operators(*blob_of(bad));
            tflite::quantizations(*blob_of(bad));
            tflite::close_shapes(bad);
            tflite::free_length(bad, kOpen);
        } catch (const Error &) {
        }
    }
}

} // namespace

int main() {
    test_inflate();
    test_litertlm();
    std::puts("ok");
}
