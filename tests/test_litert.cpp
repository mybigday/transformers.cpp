// The LiteRT backend, with a small model in the format of LiteRT-LM (fixtures/litert/generate.py). It is skipped without a
// library: $TFCPP_LITERT_LIBRARY, or the one of the system.
#include "check.h"
#include "nlohmann/json.hpp"
#include "transformers/decoder.h"
#include "transformers/gtuf.h"
#include "transformers/litert.h"
#include "transformers/models.h"
#include "transformers/pipeline.h"
#include "transformers/registry.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>

using namespace transformers;
using Ids = std::vector<int64_t>;

namespace {

constexpr size_t kLength = 32;

void same(const Tensor & got, const std::vector<float> & expected) {
    CHECK(static_cast<size_t>(got.count()) == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) CHECK(std::abs(got.as<float>()[i] - expected[i]) < 1e-3);
}

void test_session(const std::shared_ptr<Backend> & backend, const ModelSource & source) {
    SessionOptions options;
    options.cache_length = kLength;
    options.intra_op_threads = 2;
    const auto first = backend->load(source, "model.tflite", options);
    CHECK((first->signatures() == std::vector<std::string>{ "decode", "prefill_4", "prefill_16" }));
    CHECK_ERROR(first->signature("other"), "has no signature 'other'");
    const auto prefill = first->signature("prefill_4");
    CHECK(prefill->input_info("tokens").shape == (Shape{ 1, 4 }) && prefill->input_info("tokens").dtype == DType::i32);
    CHECK(prefill->input_info("mask").shape == (Shape{ 1, 1, 4, kLength })); // the open length has its value
    CHECK(prefill->outputs().size() == 2 && prefill->outputs()[0].in_place == prefill->outputs()[0].name);

    // Memory that is not aligned works too, and what is not asked for is not returned.
    ValueMap feeds;
    for (const auto & in : first->inputs()) {
        const size_t bytes = element_count(in.shape) * dtype_size(in.dtype);
        const auto   owner = std::make_shared<std::vector<int64_t>>(bytes / 8 + 16, 0);
        auto *       data  = reinterpret_cast<char *>(owner->data());
        while (reinterpret_cast<uintptr_t>(data) % 64 != 8) data += 8;
        feeds[in.name] = make_value(Tensor(in.dtype, in.shape, data, owner));
    }
    const auto out = first->run(feeds, { "logits" });
    CHECK(out.size() == 1 && out.at("logits")->shape() == (Shape{ 1, 1, 24 }));
    const auto all = first->run(feeds);
    CHECK(all.size() == 3 && std::memcmp(all.at("logits")->to_cpu().data(), out.at("logits")->to_cpu().data(), 24 * 4) == 0);

    feeds["tokens"] = make_value(Tensor(DType::i64, { 1, 1 }));
    CHECK_ERROR(first->run(feeds), "wrong type or shape");
    feeds.erase("tokens");
    CHECK_ERROR(first->run(feeds), "needs the input 'tokens'");
    CHECK_ERROR(backend->load(source, "tokenizer.json", options), "");
    options.providers.push_back({ "CUDA", {} });
    CHECK_ERROR(backend->load(source, "model.tflite", options), "no provider 'CUDA'");
}

void test_decoder(const std::shared_ptr<Backend> & backend, const ModelSourcePtr & source, const nlohmann::json & expected) {
    LoadOptions options;
    options.session.cache_length = kLength;
    const auto registry = std::make_shared<Registry>(Registry::builtin());
    const auto model    = registry->create<CausalLanguageModel>(*make_context(source, backend, options, registry));
    const auto & decoder = model->decoder();
    CHECK(decoder.max_length() == kLength && decoder.max_batch() == 1);

    const auto ids    = expected.at("ids").get<Ids>();
    const auto logits = [&](size_t n) { return expected.at("logits").at(std::to_string(n)).get<std::vector<float>>(); };
    // In every way that a text can be cut into signatures, with and without padding.
    for (const size_t n : { 1, 2, 5, 17, 23 }) {
        for (size_t before = 0; before < n; ++before) {
            AutoCache cache;
            if (before) decoder.begin(cache, { Ids(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(before)) }, kLength);
            same(decoder.begin(cache, { Ids(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n)) }, kLength), logits(n));
            CHECK(cache.length() == n);
        }
    }
    // Up to the last place: padding must not be written past it.
    AutoCache cache;
    Ids          full;
    while (full.size() < kLength) full.push_back(static_cast<int64_t>(full.size() % 24));
    const Tensor        whole = decoder.begin(cache, { full }, kLength);
    const std::vector<float> at_once(whole.as<float>(), whole.as<float>() + whole.count());
    AutoCache        other;
    Tensor              last = decoder.begin(other, { { full[0] } }, kLength);
    for (size_t i = 1; i < kLength; ++i) last = decoder.step(other, { full[i] });
    same(last, at_once);
    CHECK_ERROR(decoder.step(other, { 1 }), "cache is full");
    // A shorter text after a longer one does not see what is left of it.
    same(decoder.begin(other, { ids }, kLength), logits(23));
}

// A cache that grows, in the middle of a prompt or an answer, gives the same as one that has its length from the start.
void test_growth(const std::shared_ptr<Backend> & backend, const ModelSourcePtr & source) {
    constexpr size_t kMost = 1100, kFirst = 512;
    LoadOptions      options;
    options.session.cache_length = kMost;
    const auto registry = std::make_shared<Registry>(Registry::builtin());
    const auto context  = make_context(source, backend, options, registry);
    const auto session  = context->model({ { "model", "model" } })->session("model").signature("decode");
    CHECK((session->outputs()[0].in_place_lengths == std::vector<size_t>{ kFirst, 2 * kFirst, kMost }));
    CHECK(session->input_info("mask").shape == (Shape{ 1, 1, 1, -1 }));

    const auto model    = registry->create<CausalLanguageModel>(*context);
    const auto & decoder = model->decoder();
    CHECK(decoder.max_length() == kMost);
    Ids all;
    for (size_t i = 0; i < kMost; ++i) all.push_back(static_cast<int64_t>(i * i % 23));
    const auto part = [&](size_t n) { return std::vector<Ids>{ Ids(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n)) }; };

    AutoCache steps; // one by one, with the lengths that it comes by
    std::map<size_t, std::vector<float>> expected;
    const Tensor first = decoder.begin(steps, part(1), kMost);
    CHECK(first.count() == 24);
    for (size_t n = 2; n <= kMost; ++n) {
        const Tensor logits = decoder.step(steps, { all[n - 1] });
        if (n == 500 || n == 513 || n == 700 || n == 1025 || n == kMost) expected[n].assign(logits.as<float>(), logits.as<float>() + logits.count());
    }
    CHECK_ERROR(decoder.step(steps, { 1 }), "cache is full");
    AutoCache turns; // and as the turns of a chat, next to a short one that shares the model
    for (const auto & [n, logits] : expected) {
        same(decoder.begin(turns, part(n), n), logits);
        AutoCache once;
        same(decoder.begin(once, part(n), n), logits);
        AutoCache small;
        same(decoder.begin(small, part(500), 500), expected.at(500));
    }
    same(decoder.begin(turns, part(700), 700), expected.at(700)); // back to a shorter one
    StaticCache fixed(700), more(kMost + 1); // has its length from the start, and does not grow
    same(decoder.begin(fixed, part(500), 500), expected.at(500));
    same(decoder.begin(fixed, part(700), 700), expected.at(700));
    CHECK(fixed.reused() == 500 && decoder.max_length(fixed) == 700);
    CHECK_ERROR(decoder.begin(fixed, part(701), 701), "room for only 700");
    CHECK_ERROR(decoder.begin(more, part(1), 1), "takes only");
    const auto path = std::filesystem::temp_directory_path() / "tfcpp_test_litert_cache.safetensors";
    turns.save(path);
    const auto loaded = AutoCache::load(path);
    same(decoder.begin(*loaded, part(1025), 1025), expected.at(1025));
    CHECK(loaded->reused() == 700);
    std::filesystem::remove(path);
}

// Repos with a .tflite graph, a config and a tokenizer or processor (fixtures/tflite/generate.py)
void test_pipelines(const std::shared_ptr<Backend> & backend) {
    const std::string dir      = FIXTURES "/tflite/";
    const auto        expected = nlohmann::json::parse(std::ifstream(dir + "expected.json"));
    const auto        near     = [](const std::vector<Label> & labels, const std::vector<std::string> & names, const nlohmann::json & scores) {
        CHECK(labels.size() == names.size());
        for (const auto & label : labels) {
            const auto i = static_cast<size_t>(std::find(names.begin(), names.end(), label.label) - names.begin());
            CHECK(i < names.size() && std::abs(label.score - scores[i].get<double>()) < 1e-5);
        }
    };
    TextClassification::Options all;
    all.top_k            = 3;
    // The same from a directory and from one file
    const auto packed = std::filesystem::temp_directory_path() / "tfcpp_test_litert.gtuf";
    gtuf::pack(*open_directory(std::filesystem::u8path(dir + "text")), packed);
    for (const auto & path : { std::filesystem::u8path(dir + "text"), packed }) {
        const auto             classify = pipeline<TextClassification>(path, backend);
        std::vector<TextInput> texts;
        for (const auto & item : expected["text"].items()) texts.emplace_back(item.key());
        const auto labels = classify->run_batch(texts, all);
        for (size_t i = 0; i < texts.size(); ++i) near(labels[i], { "bad", "fair", "good" }, expected["text"][texts[i].text]);
    }
    std::error_code ignored;
    std::filesystem::remove(packed, ignored);

    Image image{ 9, 7, 3, {} };
    for (int i = 0; i < 9 * 7; ++i) {
        for (const int c : expected["image"]["color"]) image.pixels.push_back(static_cast<uint8_t>(c));
    }
    ImageClassification::Options three;
    three.top_k = 3;
    near(pipeline<ImageClassification>(dir + "image", backend)->run(image, three), { "red", "green", "blue" }, expected["image"]["scores"]);

    for (const auto & item : expected["decoder"].items()) CHECK(pipeline<TextGeneration>(dir + "decoder", backend)->run(Prompt(item.key())).text.find(item.value().get<std::string>()) != std::string::npos);
    CHECK_ERROR(pipeline<TextClassification>(dir + "flex", backend), "it needs the operator Erf of TensorFlow");
}

} // namespace

int main() {
    const char *             path = std::getenv("TFCPP_LITERT_LIBRARY");
    std::shared_ptr<Backend> backend;
    try {
        backend = make_litert_backend(std::filesystem::u8path(path ? path : ""));
    } catch (const Error & e) {
        std::printf("skipped: %s\n", e.what());
        return 77;
    }
    test_session(backend, *open_model(FIXTURES "/litert/tiny.litertlm"));
    for (const std::string name : { "tiny", "tiny_embedder", "tiny_npu" }) {
        const std::string logits = name == "tiny" ? name : "tiny_embedder";
        test_decoder(backend, open_model(FIXTURES "/litert/" + name + ".litertlm"), nlohmann::json::parse(std::ifstream(FIXTURES "/litert/" + logits + ".json")));
    }
    for (const std::string name : { "tiny", "tiny_embedder" }) test_growth(backend, open_model(FIXTURES "/litert/" + name + ".litertlm"));
    test_pipelines(backend);
    // An accelerator that is not there must not become the CPU.
    SessionOptions npu;
    npu.providers = { { "NPU", {} } };
    CHECK_ERROR(backend->load(*open_model(FIXTURES "/litert/tiny.litertlm"), "model.tflite", npu), "nothing of it can run on the NPU");
    // The runtime loads a file that is compiled for an NPU also without one.
    const auto compiled = open_model(FIXTURES "/litert");
    CHECK_ERROR(backend->load(*compiled, "tiny_dispatch.tflite", {}), "it is compiled for an NPU");
    CHECK_ERROR(backend->load(*compiled, "tiny_dispatch.tflite", npu)->run({ { "x", make_value(Tensor(DType::f32, { 1 })) } }), "NPU");
    std::printf("ok, LiteRT %s\n", backend->version().c_str());
}
