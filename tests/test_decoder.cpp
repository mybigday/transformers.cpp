// Every kind of cache, with small models that must all give the same logits (fixtures/generation/decoders.py):
// each step with a cache must be the same as running the whole text again.
//   test_decoder --provider <name> [cache...]    the same in the memory of an accelerator, such as WebGPU; or only these caches, as they are loaded by default
//   test_decoder <repo dir> [dtype] [provider]   checks a real model the same way
#include "check.h"
#include "ort_library.h"
#include "transformers/decoder.h"
#include "transformers/ort.h"
#include "transformers/registry.h"
#include "transformers/stop.h"

#include <chrono>
#include <cmath>
#include <map>
#include <random>
#include <thread>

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
        AutoCache cache;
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
        AutoCache cache;
        const Tensor logits = decoder.begin(cache, { a, b }, 701);
        const auto   size   = static_cast<size_t>(logits.shape().back());
        same(alone(a), logits.as<float>(), "the first of two long texts");
        same(alone(b), logits.as<float>() + size, "the second of two long texts");
    }

    void steps() {
        AutoCache cache;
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

    // Stopped at any moment, of the first text or of one that goes on, the cache is as good as before.
    void stops(size_t most, std::chrono::microseconds step) {
        AutoCache cache;
        Ids          ids;
        size_t       stopped = 0, kept = 0;
        for (int i = 0; i < 40; ++i) {
            if (ids.size() + 8 > most) ids.clear();
            const size_t had = ids.empty() ? 0 : cache.length();
            for (const int64_t id : text(ids.empty() ? 4 : std::max<size_t>(8, most / 4))) ids.push_back(id);
            if (ids.size() > most) ids.resize(most);
            const StopSource stop;
            bool             ended = false;
            {
                const StopScope scope(stop.token());
                if (i % 8 == 0) stop.request(); // small models are done too soon for the other thread
                std::thread other([&] {
                    std::this_thread::sleep_for(step * (i % 8));
                    stop.request();
                });
                try {
                    decoder.begin(cache, { ids }, ids.size());
                } catch (const Cancelled &) {
                    ended = true;
                }
                other.join();
            }
            if (ended) {
                ++stopped;
                CHECK(cache.length() < ids.size());
                kept += had && cache.length() >= had;
                ids.back() = text(1)[0]; // the next one is another text
            }
            if (i % 3 == 0) ids.push_back(text(1)[0]);
            if (ids.size() > most) ids.resize(most);
            same(alone(ids), decoder.begin(cache, { ids }, ids.size()).as<float>(), "after a stop");
        }
        std::printf("%s: stopped %zu of 40, %zu with the text before\n", name, stopped, kept);
        CHECK(stopped > 0);
    }

    // What generate() returns until then
    void stopped_text(size_t beams) {
        const StopSource  stop;
        GenerationOptions o;
        o.max_new_tokens = 6;
        const Ids prompt = text(4);
        const auto whole = generate(decoder, { prompt }, o).at(0).ids;
        if (beams > 1) o.num_beams = beams;
        o.stop = stop.token();
        if (beams == 1) {
            const auto some = generate(decoder, { prompt }, o, [&, n = 0](size_t, int64_t) mutable {
                if (++n == 3) stop.request();
                return std::nullopt;
            }).at(0);
            CHECK(some.finish == FinishReason::cancelled && some.ids == Ids(whole.begin(), whole.begin() + 3));
        } else {
            CHECK(generate(decoder, { prompt }, o).at(0).finish == FinishReason::length);
            stop.request();
        }
        const auto none = generate(decoder, { prompt, prompt }, o);
        CHECK(none.size() == 2 && none[1].ids.empty() && none[1].finish == FinishReason::cancelled);
    }

    void batches() {
        // Of the same length, and with padding when the model takes it.
        for (const bool padding : { false, true }) {
            if (padding && !decoder.takes_padding()) {
                AutoCache cache;
                CHECK_ERROR(decoder.begin(cache, { text(3), text(4) }, 10), "same length");
                continue;
            }
            AutoCache     cache;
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

    // The caches that a program can choose. `length`: how many tokens the graph has room for, when that is in it.
    void kinds(bool writes_in_place, size_t length) {
        const Ids         ids = text(5);
        GenerationOptions o;
        o.max_new_tokens = 15;
        const auto expected = generate(decoder, { ids }, o).at(0).ids;
        AutoCache  automatic;
        CHECK(automatic.implementation() == std::string("auto"));
        decoder.begin(automatic, { ids }, 10);
        CHECK(automatic.implementation() == std::string(length ? "static" : "dynamic"));

        DynamicCache dynamic;
        if (length) {
            CHECK_ERROR(decoder.begin(dynamic, { ids }, 10), "needs a StaticCache");
            CHECK_ERROR(generate(decoder, { ids }, o, nullptr, nullptr, &dynamic), "needs a StaticCache");
            StaticCache all, more(length + 1);
            CHECK(decoder.max_length(all) == length);
            CHECK_ERROR(decoder.begin(more, { ids }, 10), "takes only");
        } else {
            CHECK(generate(decoder, { ids }, o, nullptr, nullptr, &dynamic).at(0).ids == expected);
        }

        StaticCache fixed(12);
        if (!length && !writes_in_place) {
            CHECK_ERROR(decoder.begin(fixed, { ids }, 10), "needs a DynamicCache");
            return;
        }
        if (!length) {
            StaticCache unknown;
            CHECK_ERROR(decoder.begin(unknown, { ids }, 10), "needs max_cache_len");
        }
        for (int turn = 0; turn < 2; ++turn) { // the text ends when it is full
            const auto out = generate(decoder, { ids }, o, nullptr, nullptr, &fixed).at(0);
            CHECK(out.ids == Ids(expected.begin(), expected.begin() + 7) && out.finish == FinishReason::length);
        }
        o.num_beams = 2;
        CHECK(generate(decoder, { ids }, o, nullptr, nullptr, &fixed).at(0).ids.size() == 7);
        CHECK_ERROR(generate(decoder, { text(13) }, o, nullptr, nullptr, &fixed), "room for only 12");
        CHECK_ERROR(decoder.begin(fixed, { text(13) }, 13), "room for only 12");
        // Of any kind, from the file of another one
        decoder.begin(automatic, { ids }, 10);
        const std::string bytes = automatic.bytes();
        const auto        blob  = memory_blob(bytes.data(), bytes.size());
        const auto        saved = StaticCache::load(blob, 12);
        const Ids         longer{ ids[0], ids[1], ids[2], ids[3], ids[4], 3 };
        same(alone(longer), decoder.begin(*saved, { longer }, 6).as<float>(), "a StaticCache from a file");
        CHECK(saved->reused() == 5);
        CHECK_ERROR(decoder.begin(*StaticCache::load(blob, 4), { { 1 } }, 1), "room for only 4");
        if (!length) CHECK(DynamicCache::load(blob)->length() == 5);
    }

    // A cache that lives on: longer texts, other ends, and more room than at first.
    void reuse(bool can_go_back, size_t most, bool can_grow = true) {
        AutoCache cache;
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
        CHECK_ERROR(AutoCache().save(path), "is empty");
        const std::string bytes = cache.bytes();
        CHECK(bytes == open_file(path)->text());
        CHECK_ERROR(AutoCache::load(memory_blob(bytes.data(), bytes.size() / 2)), "cannot load the cache");
        for (int turn = 0; turn < 2; ++turn) {
            const auto loaded = turn ? AutoCache::load(path) : AutoCache::load(memory_blob(bytes.data(), bytes.size()));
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

// Values that stay on the device: read, written, selected, and taken from the application
void check_device_memory(Session & graph) {
    const Shape    shape{ 2, 2, 5, 8 };
    const auto     name = "past_key_values.0.key";
    const ValuePtr memory = graph.allocate(name, shape);
    CHECK(!memory->on_cpu() && memory->device_memory() && memory->shape() == shape);
    const auto at = [&](int64_t b, int64_t t) { return static_cast<float>(100 * b + t); };
    CHECK(graph.edit(memory, [&](void * data) {
        for (int64_t i = 0; i < 160; ++i) static_cast<float *>(data)[i] = at(i / 80, i / 8 % 5);
    }));
    const auto check = [&](const ValuePtr & value, const Shape & expected, const auto & number) {
        const Tensor t = value->to_cpu();
        CHECK(t.shape() == expected);
        for (int64_t i = 0; i < static_cast<int64_t>(t.count()); ++i) CHECK(t.as<float>()[i] == number(i));
    };
    check(memory, shape, [&](int64_t i) { return at(i / 80, i / 8 % 5); });
    CHECK(graph.edit(memory, [](void * data) { static_cast<float *>(data)[0] += 7; })); // what is there can be read
    check(memory, shape, [&](int64_t i) { return at(i / 80, i / 8 % 5) + (i == 0 ? 7.f : 0.f); });
    graph.edit(memory, [](void * data) { static_cast<float *>(data)[0] -= 7; });

    const ValuePtr rows = graph.gather(memory, 0, { 1, 1, 0 }), tokens = graph.gather(memory, 2, { 0, 1, 2 });
    CHECK(rows && tokens && !rows->on_cpu() && !tokens->on_cpu());
    check(rows, { 3, 2, 5, 8 }, [&](int64_t i) { return at(i / 80 < 2, i / 8 % 5); });
    check(tokens, { 2, 2, 3, 8 }, [&](int64_t i) { return at(i / 48, i / 8 % 3); });
    const ValuePtr to = graph.allocate(name, shape);
    CHECK(graph.gather(memory, 0, { 1, 0 }, to) == to);
    check(to, shape, [&](int64_t i) { return at(1 - i / 80, i / 8 % 5); });
    CHECK(!graph.gather(make_value(Tensor(DType::f32, shape)), 0, { 0 }));

    // `memory` stands for a buffer of the application
    bool released = false;
    {
        const std::shared_ptr<void> owner(&released, [](bool * flag) { *flag = true; });
        const ValuePtr              mine = graph.wrap(name, shape, memory->device_memory(), owner);
        CHECK(!mine->on_cpu() && mine->device_memory() == memory->device_memory());
        check(mine, shape, [&](int64_t i) { return at(i / 80, i / 8 % 5); });
        graph.edit(mine, [](void * data) { static_cast<float *>(data)[1] = -1; });
    }
    CHECK(released && memory->to_cpu().as<float>()[1] == -1);
    CHECK_ERROR(graph.wrap(name, shape, nullptr), "is null");
}

} // namespace

int main(int argc, char ** argv) {
    std::shared_ptr<Backend> backend;
    try {
        backend = make_ort_backend(ort_library());
    } catch (const Error & e) {
        std::printf("skipped: %s\n", e.what());
        return 77;
    }
    const std::string provider = argc > 2 && std::string(argv[1]) == "--provider" ? argv[2] : "";
    if (argc > 1 && provider.empty()) {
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
        test.reuse(!state, 60);
        test.stops(1200, std::chrono::milliseconds(30));
        std::printf("ok\n");
        return 0;
    }

    const auto                                                 source = open_model(FIXTURES "/generation");
    const nlohmann::json                                       config{ { "max_position_embeddings", 32 } };
    std::map<std::string, std::vector<std::vector<float>>>     first; // by the name of the model, or "" for those with the same logits
    const double                                               tolerance = provider.empty() ? 1e-5 : 1e-3;
    const auto check = [&](const std::string & name, bool fused) {
        SessionOptions how;
        how.fuse_operators  = fused;
        if (!provider.empty()) how.providers.push_back({ provider, {} });
        const auto    model = std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", backend->load(*source, name + ".onnx", how) } });
        const auto &  outputs = model->session("decoder").outputs();
        const bool    rotary  = name == "turned" || name == "table" || name == "sections" || name == "uneven";
        // Caches that grow are in place when their attention is one operator, which takes the whole mask.
        const bool grows = name == "growing" || name == "causal" || name == "single" || name == "state" || rotary;
        // WebGPU has the operator only for masks that hide all later tokens.
        const bool by_mask = fused && (provider == "WebGPU" ? name == "causal" : grows);
        const bool in_place = name == "shared" || (name == "told" && provider != "WebGPU") || name == "scatter" || by_mask;
        CHECK((outputs[0].in_place == (in_place ? "past_key_values.0.key" : "") || outputs[0].name == "logits"));
        CHECK(outputs[0].in_place_masked == by_mask);
        if (name == "growing" && !provider.empty()) check_device_memory(model->session("decoder"));
        const Decoder decoder(model, config);
        CHECK(decoder.max_length() == (name == "static" || name == "scatter" ? 24u : 32u));
        CHECK(decoder.takes_padding() == (name == "growing" || name == "causal" || name == "combined" || name == "scatter" || name == "single" || rotary));

        std::vector<std::vector<float>> now;
        Test                            test{ name.c_str(), decoder, tolerance, 32 };
        for (const size_t length : { 1, 5, 20 }) now.push_back(test.alone(test.text(length)));
        auto & expected = first[rotary || name == "state" ? name : ""];
        if (expected.empty()) expected = now;
        for (size_t i = 0; i < 3; ++i) test.same(expected[i], now[i].data(), "compared with the first model");
        test.steps();
        test.batches();
        test.reuse(name != "state", 24);
        test.kinds(in_place, name == "static" || name == "scatter" ? 24 : 0);
        test.stops(24, std::chrono::microseconds(20));
        test.stopped_text(1);
        test.stopped_text(2);

        // The same when the graph computes only the last logits.
        SessionOptions last = how;
        last.last_position_of = "logits";
        const auto short_model = std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", backend->load(*source, name + ".onnx", last) } });
        for (const auto & o : short_model->session("decoder").outputs()) CHECK(o.name != "logits" || o.shape[1] == 1);
        const Decoder short_decoder(short_model, config);
        Test          again{ name.c_str(), short_decoder, tolerance, 32 };
        for (const size_t length : { 1, 5, 20 }) {
            const Ids ids = again.text(length);
            again.same(test.alone(ids), again.alone(ids).data(), "only the last logits");
        }
        again.batches();
        std::printf("%s%s is ok\n", name.c_str(), fused ? ", fused," : "");
    };
    if (argc > 3) {
        for (int i = 3; i < argc; ++i) check(argv[i], true);
        return 0;
    }
    for (const bool fused : { false, true }) { // as written, and with attention as one operator
        for (const char * name : { "growing", "causal", "combined", "shared", "told", "static", "scatter", "single", "state", "turned", "table", "sections", "uneven" }) check(name, fused);
    }
    // Masks that show some later tokens, or no padding: attention as one operator must see the same.
    for (const std::string name : { "greater", "prefix", "late", "chosen", "voice" }) {
        SessionOptions plain;
        plain.fuse_operators = false;
        const auto a = backend->load(*source, name + ".onnx", plain), b = backend->load(*source, name + ".onnx");
        for (const int64_t past : { 0, 3 }) {
            ValueMap     in;
            std::mt19937 random(7);
            const int64_t length = past ? 1 : 6, voice = name == "voice" && !past ? 2 : 0; // of the length, what does not come with the ids
            Tensor        ids(DType::i64, { 1, length - voice }), places(DType::i64, { 1, length }), mask(DType::i64, { 1, past + length });
            for (int64_t i = 0; i < length; ++i) places.as<int64_t>()[i] = past + i;
            for (size_t i = 0; i < ids.count(); ++i) ids.as<int64_t>()[i] = static_cast<int64_t>(random() % 32);
            std::fill_n(mask.as<int64_t>(), past + length, 1);
            in = { { "input_ids", make_value(ids) }, { "position_ids", make_value(places) }, { "attention_mask", make_value(mask) } };
            if (name == "voice") in["voice"] = make_value(Tensor(DType::f32, { 1, voice, 16 }));
            for (const char * kind : { "key", "value" }) {
                Tensor x(DType::f32, { 1, 2, past, 8 });
                for (size_t i = 0; i < x.count(); ++i) x.as<float>()[i] = static_cast<float>(random() % 100) / 100;
                in[std::string("past_key_values.0.") + kind] = make_value(x);
            }
            const Tensor x = a->run(in).at("logits")->to_cpu(), y = b->run(in).at("logits")->to_cpu(); // of all tokens
            CHECK((x.shape() == Shape{ 1, length, 32 }) && x.shape() == y.shape());
            CHECK(difference(copy(x), y.as<float>()) <= 1e-5);
        }
    }
}
