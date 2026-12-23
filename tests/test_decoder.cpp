// Every kind of cache, with small models that must all give the same logits (fixtures/generation/decoders.py):
// each step with a cache must be the same as running the whole text again.
//   test_decoder <repo dir> [dtype] [provider]   checks a real model the same way
#include "check.h"
#include "ort_library.h"
#include "transformers/decoder.h"
#include "transformers/ort.h"
#include "transformers/registry.h"

#include <cmath>
#include <map>
#include <random>

using namespace transformers;
using Ids = std::vector<int64_t>;

namespace {

std::vector<float> copy(const Tensor & t) { return { t.as<float>(), t.as<float>() + t.count() }; }

// The largest difference, relative to the largest logit.
double difference(const std::vector<float> & a, const float * b) {
    double most = 0, scale = 1;
    for (size_t i = 0; i < a.size(); ++i) {
        most  = std::max(most, static_cast<double>(std::abs(a[i] - b[i])));
        scale = std::max(scale, static_cast<double>(std::abs(a[i])));
        CHECK(!std::isnan(a[i]) && !std::isnan(b[i]));
    }
    return most / scale;
}

struct Test {
    const char *    name;
    const Decoder & decoder;
    double          tolerance;
    int64_t         vocabulary;
    std::mt19937    random{ 5 };

    Ids text(size_t length) {
        Ids out(length);
        for (auto & id : out) id = static_cast<int64_t>(random() % static_cast<uint64_t>(vocabulary));
        return out;
    }
    std::vector<float> alone(const Ids & ids) const {
        DecoderCache cache;
        return copy(decoder.begin(cache, { ids }, ids.size()));
    }
    void same(const std::vector<float> & expected, const float * got, const char * what) const {
        const double d = difference(expected, got);
        if (d <= tolerance) return;
        std::fprintf(stderr, "%s, %s: the logits differ by %g\n", name, what, d);
        CHECK(false);
    }

    // Longer than the parts that one prompt runs in
    void long_batch() {
        const Ids    a = text(700), b = text(700);
        DecoderCache cache;
        const Tensor logits = decoder.begin(cache, { a, b }, 701);
        const auto   size   = static_cast<size_t>(logits.shape().back());
        same(alone(a), logits.as<float>(), "the first of two long texts");
        same(alone(b), logits.as<float>() + size, "the second of two long texts");
    }

    void steps() {
        DecoderCache cache;
        Ids          ids    = text(7);
        Tensor       logits = decoder.begin(cache, { ids }, 20);
        for (int i = 0;; ++i) {
            same(alone(ids), logits.as<float>(), "a step");
            CHECK(cache.length() == ids.size());
            if (i == 13) break;
            const int64_t next = text(1)[0];
            ids.push_back(next);
            logits = decoder.step(cache, { next });
        }
        CHECK_ERROR(decoder.step(cache, { 1, 2 }), "one token for each sequence");
    }

    void batches() {
        // Of the same length, and with padding when the model takes it.
        for (const bool padding : { false, true }) {
            if (padding && !decoder.takes_padding()) {
                DecoderCache cache;
                CHECK_ERROR(decoder.begin(cache, { text(3), text(4) }, 10), "same length");
                continue;
            }
            DecoderCache     cache;
            std::vector<Ids> ids{ text(6), text(padding ? 2 : 6), text(padding ? 4 : 6) };
            Tensor           logits = decoder.begin(cache, ids, 12);
            for (int i = 0; i < 5; ++i) {
                Ids next;
                for (size_t b = 0; b < ids.size(); ++b) {
                    same(alone(ids[b]), logits.as<float>() + static_cast<int64_t>(b) * logits.shape()[1], padding ? "a batch with padding" : "a batch");
                    next.push_back(text(1)[0]);
                    ids[b].push_back(next.back());
                }
                logits = decoder.step(cache, next);
            }
        }
    }

    // A cache that lives on: longer texts, other ends, and more room than at first.
    void reuse(bool can_go_back, size_t most, bool can_grow = true) {
        DecoderCache cache;
        Ids          ids = text(5);
        decoder.begin(cache, { ids }, 5);
        size_t reused = 0;
        for (int turn = 0; turn < 12; ++turn) {
            const size_t keep = turn % 3 == 2 ? 1 + random() % ids.size() : ids.size();
            ids.resize(keep);
            for (const int64_t id : text(1 + random() % 3)) ids.push_back(id);
            if (ids.size() > most) ids.resize(4);
            const size_t had = cache.length();
            same(alone(ids), decoder.begin(cache, { ids }, ids.size()).as<float>(), "a cache of an earlier text");
            CHECK(cache.length() == ids.size());
            reused += cache.reused();
            if (can_grow && keep == had && ids.size() > keep) CHECK(cache.reused() == had);
            if (can_grow && can_go_back && ids.size() > keep) CHECK(cache.reused() >= keep);
        }
        CHECK(reused > 0);
        // From a file, with a longer text and more room
        const auto path = std::filesystem::temp_directory_path() / ("tfcpp_test_cache_" + std::to_string(std::random_device{}()) + ".safetensors");
        cache.save(path);
        CHECK_ERROR(DecoderCache().save(path), "is empty");
        for (int turn = 0; turn < 2; ++turn) {
            const auto loaded = DecoderCache::load(path);
            Ids        longer = ids;
            if (turn == 1) longer.resize(1 + ids.size() / 2);
            if (longer.size() < most) longer.push_back(3);
            CHECK(loaded->length() == ids.size());
            const auto expected = alone(longer);
            same(expected, decoder.begin(*loaded, { longer }, longer.size() + 1).as<float>(), "a cache from a file");
            CHECK(loaded->length() == longer.size());
            if (turn == 0 && longer.size() > ids.size()) CHECK(loaded->reused() == ids.size());
            if (longer.size() < most) {
                const Tensor next = decoder.step(*loaded, { 5 });
                longer.push_back(5);
                same(alone(longer), next.as<float>(), "a step after a cache from a file");
            }
        }
        std::filesystem::remove(path);
        // The same text again: its last token has to run.
        same(alone(ids), decoder.begin(cache, { ids }, ids.size()).as<float>(), "the same text");
        CHECK(cache.reused() == (can_go_back ? ids.size() - 1 : 0));
        cache.clear();
        CHECK(cache.length() == 0);
        same(alone(ids), decoder.begin(cache, { ids }, ids.size()).as<float>(), "a cache that was cleared");
    }
};

} // namespace

int main(int argc, char ** argv) {
    std::shared_ptr<Backend> backend;
    try {
        backend = make_ort_backend(ort_library());
    } catch (const Error & e) {
        std::printf("skipped: %s\n", e.what());
        return 77;
    }
    if (argc > 1) {
        LoadOptions options;
        if (argc > 2) options.dtype = argv[2];
        if (argc > 3) options.session.providers.push_back({ argv[3], {} });
        options.session.last_position_of = "logits";
        options.session.accuracy_level   = 0; // 8 bits round differently for one token than for many
        ModelContext context(open_model(std::filesystem::u8path(argv[1])), backend, options, std::make_shared<Registry>());
        const auto   model = context.model({ { "decoder", context.has_graph("model") ? "model" : "decoder_model_merged" } });
        const Decoder decoder(model, context.config());
        std::printf("%s: %zu tokens at most, padding %d\n", argv[1], decoder.max_length(), decoder.takes_padding());
        bool state = false;
        for (const auto & in : model->session("decoder").inputs()) state = state || in.name.find("conv") != std::string::npos || in.name.find("recurrent") != std::string::npos;
        // Kernels take other paths for one token than for many.
        Test test{ "model", decoder, argc > 4 ? std::stod(argv[4]) : 2e-2, 1000 };
        test.steps();
        test.batches();
        test.long_batch();
        test.reuse(!state, 60, argc <= 3); // memory of a device cannot grow
        std::printf("ok\n");
        return 0;
    }

    const auto                                                 source = open_model(FIXTURES "/generation");
    const nlohmann::json                                       config{ { "max_position_embeddings", 32 } };
    std::map<std::string, std::vector<std::vector<float>>>     first; // by the name of the model, or "" for those with the same logits
    const auto check = [&](const std::string & name, bool fused) {
        SessionOptions how;
        how.fuse_operators  = fused;
        const auto    model = std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", backend->load(*source, name + ".onnx", how) } });
        const auto &  outputs = model->session("decoder").outputs();
        const bool    rotary  = name == "turned" || name == "table" || name == "sections" || name == "uneven";
        // Caches that grow are in place when their attention is one operator, which takes the whole mask.
        const bool grows = name == "growing" || name == "single" || name == "state" || rotary, in_place = name == "shared" || name == "told" || name == "scatter" || (fused && grows);
        CHECK((outputs[0].in_place == (in_place ? "past_key_values.0.key" : "") || outputs[0].name == "logits"));
        CHECK(outputs[0].in_place_masked == (fused && grows));
        const Decoder decoder(model, config);
        CHECK(decoder.max_length() == (name == "static" || name == "scatter" ? 24u : 32u));
        CHECK(decoder.takes_padding() == (name == "growing" || name == "combined" || name == "scatter" || name == "single" || rotary));

        std::vector<std::vector<float>> now;
        Test                            test{ name.c_str(), decoder, 1e-5, 32 };
        for (const size_t length : { 1, 5, 20 }) now.push_back(test.alone(test.text(length)));
        auto & expected = first[rotary || name == "state" ? name : ""];
        if (expected.empty()) expected = now;
        for (size_t i = 0; i < 3; ++i) test.same(expected[i], now[i].data(), "compared with the first model");
        test.steps();
        test.batches();
        test.reuse(name != "state", 24);

        // The same when the graph computes only the last logits.
        SessionOptions last = how;
        last.last_position_of = "logits";
        const auto short_model = std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", backend->load(*source, name + ".onnx", last) } });
        for (const auto & o : short_model->session("decoder").outputs()) CHECK(o.name != "logits" || o.shape[1] == 1);
        const Decoder short_decoder(short_model, config);
        Test          again{ name.c_str(), short_decoder, 1e-5, 32 };
        for (const size_t length : { 1, 5, 20 }) {
            const Ids ids = again.text(length);
            again.same(test.alone(ids), again.alone(ids).data(), "only the last logits");
        }
        again.batches();
        std::printf("%s%s is ok\n", name.c_str(), fused ? ", fused," : "");
    };
    for (const bool fused : { false, true }) { // as written, and with attention as one operator
        for (const char * name : { "growing", "combined", "shared", "told", "static", "scatter", "single", "state", "turned", "table", "sections", "uneven" }) check(name, fused);
    }
}
