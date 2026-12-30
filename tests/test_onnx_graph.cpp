// What the library reads from ONNX graphs and changes in them, without a runtime.
#include "check.h"
#include "files.h"
#include "nlohmann/json.hpp"
#include "onnx/ep_context.h"
#include "onnx/external_data.h"
#include "onnx/in_place_caches.h"
#include "onnx/proto.h"
#include "onnx/quantization.h"
#include "onnx/main_graph.h"
#include "onnx/rewrites/attention_fusion.h"
#include "onnx/rewrites/linear_attention_fusion.h"
#include "onnx/rewrites/lm_head_quantization.h"
#include "onnx/rewrites/matmul_accuracy_level.h"
#include "onnx/rewrites/transposed_weights.h"
#include "transformers/gtuf.h"
#include "transformers/optimize.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <set>

namespace fs   = std::filesystem;
namespace gtuf = transformers::gtuf;
using json = nlohmann::json;
using namespace transformers;

namespace {

void test_rewrite() {
    const auto inline_model = open_file(FIXTURES "/inline.onnx");
    const auto external     = open_file(FIXTURES "/external.onnx");
    const auto subgraph     = open_file(FIXTURES "/subgraph.onnx");
    CHECK(onnx::external_locations(*inline_model).empty());
    CHECK(onnx::external_locations(*external) == std::set<std::string>{ "external.onnx_data" });
    CHECK(onnx::external_locations(*subgraph) == std::set<std::string>{ "subgraph.onnx_data" });

    // With nothing to change, the model comes out byte for byte.
    const auto same = onnx::rewrite(*inline_model, {});
    CHECK(same.model == inline_model->text() && same.inline_moved == 0);

    onnx::RewriteOptions options;
    options.self     = onnx::Target{ "box.gtuf", 1000, inline_model->size() };
    const auto moved = onnx::rewrite(*inline_model, options);
    CHECK(moved.inline_moved == 1);
    CHECK(moved.model.size() < 1024); // the 8 KiB table is gone, the small Reshape target is not
    CHECK(onnx::external_locations(*blob_of(moved.model)) == std::set<std::string>{ "box.gtuf" });
    options.alignment = 1 << 20;
    CHECK(onnx::rewrite(*inline_model, options).inline_moved == 0);
    CHECK(onnx::rewrite(*open_file(FIXTURES "/typed.onnx"), options).inline_moved == 0);

    const auto short_file = [](const std::string &) { return onnx::Target{ "x", 0, 4096 + 8191 }; };
    onnx::RewriteOptions broken;
    broken.external = short_file;
    CHECK_ERROR(onnx::rewrite(*external, broken), "too short");
    const auto overflow = [](const std::string &) { return onnx::Target{ "x", UINT64_MAX - 10, 4096 + 8192 }; };
    broken.external = overflow;
    CHECK_ERROR(onnx::rewrite(*subgraph, broken), "overflow");

    // Weights of subgraphs become inline on request; those of the main graph do not.
    onnx::RewriteOptions nested;
    nested.external    = [](const std::string & location) { return onnx::Target{ location, 0, 1 << 20 }; };
    nested.read_nested = [](const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out) {
        onnx::append_range(*open_file(fs::path(FIXTURES) / location), offset, length, out);
    };
    CHECK(onnx::external_locations(*blob_of(onnx::rewrite(*subgraph, nested).model)).empty());
    CHECK(onnx::rewrite(*subgraph, nested).model.size() > 8192);
    CHECK(onnx::rewrite(*external, nested).external_moved == 1);

    // Damaged models must fail cleanly or pass through, never crash (run under ASan in CI).
    std::mt19937 random(1);
    for (const auto & model : { inline_model, external, subgraph }) {
        const std::string good = model->text();
        for (int i = 0; i < 3000; ++i) {
            std::string bad = good.substr(0, i % 3 ? good.size() : random() % good.size());
            for (int k = 0; k < 3 && !bad.empty(); ++k) bad[random() % std::min<size_t>(bad.size(), 700)] = static_cast<char>(random());
            try {
                options.external  = [](const std::string &) { return onnx::Target{ "x", 7, 1 << 20 }; };
                options.alignment = 1;
                onnx::rewrite(*blob_of(bad), options);
            } catch (const Error &) {
            }
        }
    }
}

// The changes that make graphs faster
// The initializers that no node reads, in the graph and those inside of it
size_t unread(const std::string & model) {
    const auto            blob = blob_of(model);
    onnx::Reader          in(*blob);
    std::set<std::string> made, read;
    const std::function<void(const onnx::Field &)> graph = [&](const onnx::Field & g) {
        onnx::each(in, g.body, g.end, [&](const onnx::Field & f) {
            if (f.number == 5) {
                onnx::each(in, f.body, f.end, [&](const onnx::Field & v) {
                    if (v.number == 8) made.insert(onnx::text_of(in, v));
                });
            }
            if (f.number == 12) read.insert(onnx::read_info(in, f).name);
            if (f.number != 1) return;
            const auto node = onnx::read_operator(in, f);
            read.insert(node.inputs.begin(), node.inputs.end());
            for (const auto & a : node.attributes) {
                if (a.graph) graph(*a.graph);
            }
        });
    };
    onnx::each(in, 0, in.size(), [&](const onnx::Field & f) {
        if (f.number == 7) graph(f);
    });
    return static_cast<size_t>(std::count_if(made.begin(), made.end(), [&](const std::string & name) { return !read.count(name); }));
}

// Whether GroupQueryAttention may skip later tokens
bool told_causal(const std::string & model) {
    const auto   blob = blob_of(model);
    onnx::Reader in(*blob);
    for (const auto & n : onnx::read_main_graph(in).nodes) {
        const auto * causal = n.type == "GroupQueryAttention" ? n.attribute("causal") : nullptr;
        if (causal) return causal->integer != 0;
    }
    return false;
}

void test_attention() {
    const auto count = [](const std::string & model, const std::string & type) {
        const std::string field = "\x22" + std::string(1, static_cast<char>(type.size())) + type; // op_type
        size_t            out   = 0;
        for (size_t at = 0; (at = model.find(field, at)) != std::string::npos; ++at) ++out;
        return out;
    };
    std::mt19937 random(3);
    for (const std::string name : { "growing", "combined", "single", "state", "static", "shared", "turned", "table", "sections", "uneven", "causal", "greater", "prefix", "late", "chosen", "voice" }) {
        const auto        model = open_file(FIXTURES "/generation/" + name + ".onnx");
        const std::string good  = model->text();
        const auto        fused = onnx::fuse_attention(*model);
        CHECK(fused.has_value() == (name != "static" && name != "shared")); // the others are one operator already, or have caches of a fixed size
        if (fused) {
            CHECK(count(*fused, "Softmax") == 0 && count(*fused, "GroupQueryAttention") + count(*fused, "MultiHeadAttention") == count(good, "Softmax"));
            CHECK(count(*fused, "RotaryEmbedding") == (name == "turned" || name == "table" || name == "sections" ? 2u : 0u));
            CHECK(!onnx::fuse_attention(*blob_of(*fused)));
            CHECK(told_causal(*fused) == (name == "causal" || name == "greater" || name == "voice")); // the masks of the others show later tokens, or are not known
            CHECK(unread(*fused) == 0); // ONNX Runtime prints a warning for each
        }
        CHECK(onnx::fuse_attention(*model, nullptr, true).has_value() == (name == "causal" || name == "greater" || name == "voice" || name == "combined")); // for providers that always hide them; the last has a cache of its own
        for (int i = 0; i < 500; ++i) {
            std::string bad = good.substr(0, i % 3 ? good.size() : random() % good.size());
            for (int k = 0; k < 3 && !bad.empty(); ++k) bad[random() % bad.size()] = static_cast<char>(random());
            try {
                const auto blob = blob_of(bad);
                onnx::in_place_caches(*blob);
                onnx::fuse_linear_attention(*blob);
                onnx::set_accuracy_level(*blob, 4);
                if (const auto out = onnx::fuse_attention(*blob)) onnx::in_place_caches(*blob_of(*out));
            } catch (const Error &) {
            }
        }
    }
}

void test_transposed_weights() {
    const auto count = [](const std::string & model, const std::string & text) {
        size_t n = 0;
        for (size_t at = 0; (at = model.find(text, at)) != std::string::npos; at += text.size()) ++n;
        return n;
    };
    const std::string turn = "\"\x09Transpose";
    const std::string merged = open_file(FIXTURES "/merged.graph")->text();
    const auto        out    = onnx::share_transposed_weights(*blob_of(merged));
    CHECK(out && count(merged, turn) == 2 && count(*out, turn) == 1); // one in each branch before
    CHECK(unread(*out) == unread(merged));
    CHECK(!onnx::share_transposed_weights(*blob_of(*out)));
    for (const char * name : { "/tied.graph", "/untied.graph" }) CHECK(!onnx::share_transposed_weights(*open_file(std::string(FIXTURES) + name)));
    std::mt19937 random(5);
    for (int i = 0; i < 500; ++i) {
        std::string bad = merged.substr(0, i % 3 ? merged.size() : random() % merged.size());
        for (int k = 0; k < 3 && !bad.empty(); ++k) bad[random() % bad.size()] = static_cast<char>(random());
        try {
            onnx::share_transposed_weights(*blob_of(bad));
        } catch (const Error &) {
        }
    }
}

void test_optimize() {
    TempDir    tmp;
    const auto repo = tmp.path / "repo";
    write(repo / "config.json", R"({"model_type":"fixture","transformers.js_config":{"dtype":"q4"}})");
    fs::create_directories(repo / "onnx");
    fs::copy_file(FIXTURES "/tied.graph", repo / "onnx" / "tied.onnx");
    write(repo / "onnx" / "tied.onnx_data", tied_data());

    std::vector<std::string> said;
    OptimizeOptions          options;
    options.log = options.warn = [&](const std::string & message) { said.push_back(message); };
    const auto size = [](const ModelSource & source, const std::string & name) { return source.get(name)->size(); };
    {
        const auto        small = optimize(open_model(repo), options);
        const std::string model = small->get("onnx/tied.onnx")->text();
        CHECK(said.size() == 1 && said[0].find("8 bits") != std::string::npos);
        CHECK(model.find("GatherBlockQuantized") != std::string::npos && model.find("Transpose") == std::string::npos && unread(model) == 0);
        CHECK(onnx::external_locations(*small->get("onnx/tied.onnx")) == std::set<std::string>{ "tied.onnx_data" });
        // 5000 rows of 2 blocks with a scale and a zero point each, once for both uses, and the product with 4 bits
        const uint64_t data = size(*small, "onnx/tied.onnx_data");
        CHECK(data >= 5000 * (64 + 8 + 2) && data < 5000 * (64 + 8 + 2) + 8192);
        const auto config = json::parse(small->get("config.json")->text());
        CHECK(config["transformers.js_config"] == json::parse(R"({"dtype":"q4","use_external_data_format":{"tied.onnx":1}})") && config["model_type"] == "fixture");

        // As a directory and as one file, and once more without a change
        gtuf::unpack(*small, tmp.path / "small");
        gtuf::pack(*small, tmp.path / "small.gtuf");
        const auto a = open_model(tmp.path / "small"), b = open_model(tmp.path / "small.gtuf");
        for (const auto & f : small->list()) CHECK(a->get(f.name)->text() == small->get(f.name)->text() && b->get(f.name)->text() == small->get(f.name)->text());
        CHECK(gtuf::verify(*open_file(tmp.path / "small.gtuf")).empty());
        said.clear();
        CHECK(optimize(a, options)->get("onnx/tied.onnx")->text() == model && said == std::vector<std::string>{ "nothing to change" });
        const auto part = small->get("onnx/tied.onnx_data")->slice(100000, 200000);
        CHECK(part->size() == 200000 && part->text() == small->get("onnx/tied.onnx_data")->text().substr(100000, 200000));
        char c;
        CHECK_ERROR(small->get("onnx/tied.onnx_data")->read(data, &c, 1), "out of bounds");
    }
    options.quantize_head = false;
    CHECK(optimize(open_model(repo), options)->get("onnx/tied.onnx")->text() == open_file(FIXTURES "/tied.graph")->text());
    options.quantize_head = true;

    // Another graph needs the old data: its name is not free then.
    fs::copy_file(FIXTURES "/scales.onnx", repo / "onnx" / "scales.onnx");
    CHECK(optimize(open_model(repo), options)->get("onnx/scales.onnx")->text() == open_file(FIXTURES "/scales.onnx")->text());
    fs::copy_file(FIXTURES "/untied.graph", repo / "onnx" / "untied.onnx");
    {
        const auto        both  = optimize(open_model(repo), options);
        const std::string model = both->get("onnx/untied.onnx")->text();
        CHECK(model.find("Gather") != std::string::npos && model.find("GatherBlockQuantized") == std::string::npos && unread(model) == 0);
        CHECK(both->contains("onnx/tied.onnx_data") && size(*both, "onnx/untied.onnx_data") < 5000 * (160 + 64 + 8 + 2) + 8192);
    }
    // Cut data, and damaged models
    write(repo / "onnx" / "tied.onnx_data", tied_data().substr(0, 5000 * 64 * 4 - 1));
    CHECK_ERROR(optimize(open_model(repo), options), "too short");
    std::mt19937      random(5);
    const std::string weights = tied_data();
    for (const char * name : { "/tied.graph", "/untied.graph" }) {
        const std::string good = open_file(std::string(FIXTURES) + name)->text();
        for (int i = 0; i < 300; ++i) {
            std::string bad = good.substr(0, i % 3 ? good.size() : random() % good.size());
            for (int k = 0; k < 3 && !bad.empty(); ++k) bad[random() % bad.size()] = static_cast<char>(random());
            std::string data;
            try {
                const auto read = [&](const std::string &, uint64_t offset, std::optional<uint64_t> length, std::string & out) { onnx::append_range(*memory_blob(weights.data(), weights.size()), offset, length, out); };
                onnx::quantize_head(*blob_of(bad), read, "new", data);
            } catch (const Error &) {
            }
        }
    }
}

void test_contexts() {
    const auto model = open_file(FIXTURES "/context.onnx");
    CHECK(onnx::context_files(*model) == std::set<std::string>{ "./context.bin" });
    CHECK(onnx::context_files(*open_file(FIXTURES "/subgraph.onnx")).empty());
    const auto append = [](const std::string & name, std::string & out) { onnx::append_range(*open_file(fs::path(FIXTURES) / name), 0, std::nullopt, out); };
    const auto whole  = onnx::embed_contexts(*model, append);
    CHECK(onnx::context_files(*blob_of(whole)).empty());
    CHECK(whole.find(open_file(FIXTURES "/context.bin")->text()) != std::string::npos && whole.find("context.bin") == std::string::npos && whole.find("QNN") != std::string::npos);
    CHECK(onnx::embed_contexts(*blob_of(whole), append) == whole);
    const auto renamed = onnx::rename_contexts(*model, [](const std::string & name) { return name + ".new"; });
    CHECK(onnx::context_files(*blob_of(renamed)) == std::set<std::string>{ "./context.bin.new" } && renamed.find("QNN") != std::string::npos);
    CHECK(onnx::rename_contexts(*blob_of(whole), [](const std::string &) { return "x"; }) == whole);

    std::mt19937      random(2);
    const std::string good = model->text();
    for (int i = 0; i < 3000; ++i) {
        std::string bad = good.substr(0, i % 3 ? good.size() : random() % good.size());
        for (int k = 0; k < 3 && !bad.empty(); ++k) bad[random() % bad.size()] = static_cast<char>(random());
        try {
            onnx::context_files(*blob_of(bad));
            onnx::embed_contexts(*blob_of(bad), [](const std::string &, std::string & out) { out += "x"; });
            onnx::rename_contexts(*blob_of(bad), [](const std::string &) { return "x"; });
        } catch (const Error &) {
        }
    }
}

void test_scales() {
    const auto model = open_file(FIXTURES "/scales.onnx");
    const auto found = onnx::quantizations(*model);
    CHECK(found.size() == 8 && found.count("e") == 0);
    for (const char * end : { "", "_out" }) {
        const auto is = [&](const std::string & name, float scale, float zero) { return found.at(name + end) == Quantization{ scale, zero }; };
        CHECK(is("a", 0.25f, 40000) && is("b", 0.5f, -3) && is("c", 2, 0) && is("d", 1.5f, -300));
    }
    CHECK(onnx::quantizations(*open_file(FIXTURES "/inline.onnx")).empty());
    std::mt19937      random(3);
    const std::string good = model->text();
    for (int i = 0; i < 3000; ++i) {
        std::string bad = good.substr(0, i % 3 ? good.size() : random() % good.size());
        for (int k = 0; k < 3 && !bad.empty(); ++k) bad[random() % bad.size()] = static_cast<char>(random());
        try {
            onnx::quantizations(*blob_of(bad));
        } catch (const Error &) {
        }
    }
}

} // namespace

int main() {
    test_rewrite();
    test_attention();
    test_transposed_weights();
    test_optimize();
    test_contexts();
    test_scales();
    std::puts("ok");
}
