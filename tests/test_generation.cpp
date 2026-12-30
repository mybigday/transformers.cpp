// The choice of tokens, compared with transformers (fixtures/generation/golden.py) and with exact
// probabilities, and the options and processors around it. `test_generation file.json` compares other cases.
#include "fake_backend.h"
#include "nlohmann/json.hpp"
#include "math/token_candidates.h"
#include "math/random.h"
#include "models/generation/logits_processors.h"
#include "models/generation/sampler.h"
#include "transformers/decoder.h"
#include "transformers/error.h"
#include "transformers/generation.h"
#include "transformers/source.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>

using namespace transformers;
using nlohmann::json;

namespace {

constexpr float kNever = -std::numeric_limits<float>::infinity();

std::vector<float> floats(const json & values) {
    std::vector<float> out;
    for (const auto & v : values) out.push_back(v.is_null() ? kNever : v.get<float>());
    return out;
}

void test_golden(const std::string & path) {
    const json golden = json::parse(open_file(std::filesystem::u8path(path))->text());
    for (const auto * kernels : math::available_kernels()) {
        size_t differences = 0;
        for (const auto & c : golden["warpers"]) {
            auto             logits  = floats(c["logits"]);
            const auto       options = GenerationOptions::from_json(c["options"]);
            math::Candidates candidates(*kernels);
            candidates.reset(logits.data(), logits.size());
            for (const auto & warp : generation::make_warpers(options)) warp(candidates);
            if (candidates.ids() == c["kept"].get<std::vector<uint32_t>>()) continue;
            ++differences;
            std::fprintf(stderr, "%s: %s: %zu tokens instead of %zu\n", kernels->name, c["options"].dump().c_str(), candidates.ids().size(), c["kept"].size());
        }
        CHECK(differences == 0);
    }
    for (const auto & c : golden["processors"]) {
        auto                       logits = floats(c["logits"]);
        const auto                 ids    = c["ids"].get<std::vector<int64_t>>();
        const std::vector<int64_t> prompt(ids.begin(), ids.begin() + c["prompt"].get<std::ptrdiff_t>());
        auto                       options = GenerationOptions::from_json(c["options"]);
        if (!options.eos_token_id) options.eos_token_id = { 0 };
        for (const auto & p : generation::make_processors(options, { prompt, *options.eos_token_id, nullptr }, c["max_length"])) p->process(ids, logits.data(), logits.size());
        const auto expected = floats(c["expected"]);
        for (size_t i = 0; i < logits.size(); ++i) {
            if (logits[i] == expected[i] || std::abs(logits[i] - expected[i]) < 1e-5f) continue;
            std::fprintf(stderr, "%s, %zu ids: logit %zu is %g instead of %g\n", c["options"].dump().c_str(), ids.size(), i, static_cast<double>(logits[i]), static_cast<double>(expected[i]));
            CHECK(false);
        }
    }
    std::printf("%zu warper and %zu processor cases are the same\n", golden["warpers"].size(), golden["processors"].size());
}

// Whether tokens come as often as their probabilities say: Pearson's chi-squared test.
void test_distribution() {
    math::Random       numbers(1, 0);
    std::vector<float> logits(1000);
    for (auto & x : logits) x = static_cast<float>(numbers.uniform() * 6 - 3);
    logits[17] = kNever;

    for (const char * text : { R"({"top_k": 0})", R"({"top_k": 0, "temperature": 0.5})", R"({"top_k": 20})", R"({"top_k": 0, "top_p": 0.3})", R"({"top_k": 0, "min_p": 0.4})",
                               R"({"top_k": 0, "typical_p": 0.4})" }) {
        auto options      = GenerationOptions::from_json(json::parse(text));
        options.do_sample = true;
        // The exact probabilities, among the tokens that stay.
        auto             copy = logits;
        math::Candidates candidates;
        candidates.reset(copy.data(), copy.size());
        for (const auto & warp : generation::make_warpers(options)) warp(candidates);
        std::vector<double> expected(logits.size());
        double              sum = 0;
        for (const uint32_t id : candidates.ids()) sum += expected[id] = std::exp(static_cast<double>(logits[id]) / options.temperature.value_or(1));

        constexpr int       kDraws = 40000;
        std::vector<int>    counts(logits.size());
        generation::Sampler sampler(options, 7, 0);
        for (int i = 0; i < kDraws; ++i) {
            std::vector<float> row = logits;
            ++counts[static_cast<size_t>(sampler.pick(row.data(), row.size()))];
        }
        double chi = 0;
        int    freedom = -1;
        for (size_t i = 0; i < logits.size(); ++i) {
            const double e = expected[i] / sum * kDraws;
            if (e == 0) {
                CHECK(counts[i] == 0);
                continue;
            }
            chi += (counts[i] - e) * (counts[i] - e) / e;
            ++freedom;
        }
        // About normal, with this mean and deviation. The seed is fixed, so this does not fail by chance.
        const double z = (chi - freedom) / std::sqrt(2.0 * freedom);
        std::printf("%-40s %4d tokens, chi-squared is %+.2f deviations from what is expected\n", text, freedom + 1, z);
        CHECK(std::abs(z) < 4);
    }
}

void test_draw() {
    // The ends of the range, with and without a list, and no mass at either end.
    std::vector<float> logits(700, kNever);
    logits[300] = 1;
    logits[600] = 1;
    for (const bool listed : { false, true }) {
        auto             copy = logits;
        math::Candidates c;
        c.reset(copy.data(), copy.size());
        if (listed) c.top_k(2);
        CHECK(c.draw(0) == 300);
        CHECK(c.draw(0.4999) == 300);
        CHECK(c.draw(0.5001) == 600);
        CHECK(c.draw(std::nextafter(1.0, 0.0)) == 600);
        CHECK(c.most_likely() == 300);
    }
    math::Candidates   c;
    std::vector<float> none(10, kNever), nan(10, std::nanf("")), equal(100000, 0.5f);
    CHECK_ERROR(c.reset(none.data(), none.size()), "no token is possible");
    CHECK_ERROR(c.reset(nan.data(), nan.size()), "no token is possible");
    std::vector<float> some = logits;
    some[5]                 = std::nanf("");
    c.reset(some.data(), some.size());
    CHECK_ERROR(c.draw(0.5), "not numbers");
    c.reset(equal.data(), equal.size());
    c.top_k(10);
    CHECK(c.ids().size() == equal.size()); // all are as likely as the tenth

    // From the reference implementation of xoshiro256++, with a state of splitmix64.
    math::Random a(1, 2), b(1, 2), other(1, 3), far(2, 2);
    const auto   first = a.next();
    CHECK(first == b.next() && first != other.next() && first != far.next());
    for (int i = 0; i < 1000; ++i) {
        const double u = a.uniform();
        CHECK(u >= 0 && u < 1);
    }
}

void test_options() {
    const auto o = GenerationOptions::from_json(json::parse(R"({"eos_token_id": 3, "top_k": null, "max_length": 100, "top_p": 0.9, "sequence_bias": [[[1, 2], -1.5]]})"));
    CHECK(o.eos_token_id == std::vector<int64_t>{ 3 } && !o.top_k && o.top_p == 0.9 && o.sequence_bias->at(0).second == -1.5);
    GenerationOptions mine;
    mine.max_new_tokens = 5;
    mine.top_p          = 0.5;
    const auto both     = mine.with_defaults(o);
    CHECK(both.max_new_tokens == size_t(5) && !both.max_length && both.top_p == 0.5 && both.eos_token_id);
    CHECK(!o.seed);
    CHECK(GenerationOptions::from_json(json::parse(R"({"seed": 7})")).seed == uint64_t(7));
    CHECK_ERROR(GenerationOptions::from_json(json::parse(R"({"seed": 1.5})")), "seed");
    CHECK_ERROR(GenerationOptions::from_json(json::parse(R"({"top_p": "x"})")), "top_p");
    mine.temperature = 0;
    CHECK_ERROR(generation::make_warpers(mine), "do_sample");
}

// A decoder that remembers in two ways: by token, and in a state that cannot go back.
void test_checkpoints() {
    size_t runs = 0, tokens = 0;
    auto   graph = std::make_shared<FakeSession>(Graph{
        { info("input_ids", DType::i64, { -1, -1 }), info("attention_mask", DType::i64, { -1, -1 }), info("past_key_values.0.key", DType::f32, { -1, 1, -1, 1 }), info("past_conv.0", DType::f32, { -1, 1 }) },
        { info("logits", DType::f32, { -1, -1, 2 }), info("present.0.key", DType::f32, { -1, 1, -1, 1 }), info("present_conv.0", DType::f32, { -1, 1 }) },
        [&](const ValueMap & in) {
            const Tensor ids = in.at("input_ids")->to_cpu(), past = in.at("past_key_values.0.key")->to_cpu(), conv = in.at("past_conv.0")->to_cpu();
            const auto   before = past.shape()[2], count = ids.shape()[1];
            Tensor       keys(DType::f32, { 1, 1, before + count, 1 }), state(DType::f32, { 1, 1 }), logits(DType::f32, { 1, count, 2 });
            std::copy_n(past.as<float>(), before, keys.as<float>());
            float now = conv.as<float>()[0], sum = 0;
            for (int64_t i = 0; i < count; ++i) {
                const auto id                  = static_cast<float>(ids.as<int64_t>()[i]);
                keys.as<float>()[before + i]   = id;
                now                            = std::fmod(now * 3 + id, 9973.0f);
                logits.as<float>()[2 * i]      = now;
            }
            for (int64_t i = 0; i < before + count; ++i) sum += keys.as<float>()[i];
            logits.as<float>()[2 * count - 1] = sum;
            state.as<float>()[0]              = now;
            ++runs;
            tokens += static_cast<size_t>(count);
            return ValueMap{ { "logits", make_value(logits) }, { "present.0.key", make_value(keys) }, { "present_conv.0", make_value(state) } };
        } });
    const Decoder decoder(std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", graph } }), json::object());
    const auto    answer = [&](DecoderCache & cache, const std::vector<int64_t> & ids) {
        const Tensor out = decoder.begin(cache, { ids }, ids.size() + 4);
        return std::vector<float>(out.as<float>(), out.as<float>() + 2);
    };

    // Texts that begin like the last one, for different lengths, with tokens after each
    math::Random numbers(3, 0);
    DecoderCache cache;
    std::vector<int64_t> ids;
    size_t               reused = 0;
    for (int i = 0; i < 300; ++i) {
        ids.resize(static_cast<size_t>(numbers.uniform() * static_cast<double>(ids.size() + 1)));
        const size_t more = 1 + static_cast<size_t>(numbers.uniform() * 300);
        for (size_t k = 0; k < more; ++k) ids.push_back(static_cast<int64_t>(numbers.uniform() * 100));
        DecoderCache fresh(false);
        CHECK(answer(cache, ids) == answer(fresh, ids) && cache.length() == ids.size());
        reused += cache.reused() > 0;
        for (int64_t token = 0; token < 3; ++token) {
            const Tensor a = decoder.step(cache, { token }), b = decoder.step(fresh, { token });
            CHECK(a.as<float>()[0] == b.as<float>()[0] && a.as<float>()[1] == b.as<float>()[1]);
        }
    }
    CHECK(reused > 30);

    // The next turn of a chat whose template writes the last answer in another way
    DecoderCache chat;
    ids.assign(1000, 1);
    answer(chat, ids);
    decoder.step(chat, { 5 });
    ids.back() = 7;
    ids.insert(ids.end(), 20, 2);
    tokens = 0;
    answer(chat, ids);
    CHECK(chat.reused() == 984 && tokens == 36);
    // Questions about one text: from the third on, only they run.
    DecoderCache questions;
    for (int64_t q = 0; q < 4; ++q) {
        ids.assign(500, 1);
        ids.insert(ids.end(), 100, 2 + q);
        tokens = 0;
        answer(questions, ids);
        CHECK(tokens == (q < 2 ? 600 : 100));
    }
    // From a file, with the places that it can go back to
    const auto path = std::filesystem::temp_directory_path() / ("tfcpp_test_cache_" + std::to_string(std::random_device{}()) + ".safetensors");
    questions.save(path);
    const auto loaded = DecoderCache::load(path);
    CHECK(loaded->length() == 600);
    ids.assign(500, 1);
    ids.insert(ids.end(), 100, 9);
    DecoderCache alone(false);
    tokens = 0;
    CHECK(answer(*loaded, ids) == answer(alone, ids) && tokens == 700 && loaded->reused() == 500);
    loaded->save(path); // the file is free again after the first use, also on Windows
    CHECK(DecoderCache::load(path)->length() == 600);
    // Of another model
    const Decoder other(std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{ { "decoder", graph } }, "x"), json::object());
    auto          wrong = DecoderCache::load(path);
    CHECK_ERROR(other.begin(*wrong, { ids }, ids.size()), "another model");
    CHECK_ERROR(wrong->save(path), "nothing new to save");
    wrong.reset(); // Windows does not let others write to a file that is mapped
    const std::string bytes = open_file(path)->text();
    const auto        load  = [&](const std::string & text) {
        std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
        return DecoderCache::load(path);
    };
    CHECK_ERROR(load(""), "too short");
    CHECK_ERROR(load(std::string(100, 'x')), "not a safetensors file");
    CHECK_ERROR(load(bytes.substr(0, bytes.size() - 1)), "not complete");
    // Whatever is wrong with the header, there is an answer or an error, and no crash.
    const size_t header = static_cast<uint8_t>(bytes[0]) + 256u * static_cast<uint8_t>(bytes[1]);
    size_t       refused = 0;
    for (size_t i = 0; i < 500; ++i) {
        std::string changed = bytes;
        changed[8 + static_cast<size_t>(numbers.uniform() * static_cast<double>(header))] = static_cast<char>('0' + i % 10);
        try {
            answer(*load(changed), ids);
        } catch (const Error &) {
            ++refused;
        }
    }
    CHECK(refused > 300);
    std::filesystem::remove(path);
    // A text that nothing comes after runs at once.
    DecoderCache once(false);
    runs = 0;
    ids.resize(500);
    answer(once, ids);
    CHECK(runs == 1);
    // Longer ones run in parts.
    ids.assign(1100, 3);
    runs = 0;
    const auto parts = answer(once, ids);
    CHECK(runs == 3 && parts == answer(cache, ids));
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 1) {
        test_golden(argv[1]);
        return 0;
    }
    test_golden(FIXTURES "/generation/golden.json");
    test_distribution();
    test_draw();
    test_options();
    test_checkpoints();
    std::printf("ok\n");
}
