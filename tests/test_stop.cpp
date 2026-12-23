// Runs that end early: the token, and tasks with graphs that request the stop themselves
#include "fake_backend.h"
#include "transformers/pipeline.h"

#include <atomic>
#include <random>
#include <thread>

using namespace transformers;

namespace {

void test_token() {
    CHECK(!StopToken().possible() && !StopToken().requested() && !current_stop().possible());
    const StopSource source;
    const StopToken  token = source.token();
    int              calls = 0;
    {
        const StopCallback gone(token, [&] { calls += 100; });
    }
    const StopCallback before(token, [&] { ++calls; });
    const StopCallback never(StopToken(), [&] { calls += 100; });
    {
        const StopScope scope(token);
        throw_if_stopped();
        {
            const StopScope inner{ StopToken() }; // changes nothing
            source.request();
            source.request();
            CHECK(current_stop().requested());
            CHECK_ERROR(throw_if_stopped(), "stopped");
            const StopSource other;
            const StopScope  another(other.token());
            throw_if_stopped();
        }
        CHECK_ERROR(throw_if_stopped(), "stopped");
        std::thread([] { throw_if_stopped(); }).join(); // of this thread only
    }
    throw_if_stopped();
    CHECK(calls == 1);
    const StopCallback after(token, [&] { calls += 10; });
    CHECK(calls == 11);

    // Requests while callbacks come and go
    for (int i = 0; i < 200; ++i) {
        const StopSource  s;
        std::atomic<bool> called{ false };
        std::thread       other([&] { s.request(); });
        for (int k = 0; k < 5; ++k) const StopCallback c(s.token(), [&] { called = true; });
        const StopCallback last(s.token(), [&] { called = true; });
        other.join();
        CHECK(called);
    }
}

void test_tasks() {
    const auto dir = std::filesystem::temp_directory_path() / ("tfcpp_test_stop_" + std::to_string(std::random_device{}()));
    write(dir / "tokenizer.json", R"({"added_tokens":[],"pre_tokenizer":{"type":"WhitespaceSplit"},"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"b":1,"c":2,"d":3}}})");
    write(dir / "tokenizer_config.json", R"({"pad_token":"a"})");
    write(dir / "config.json", R"({"model_type":"bert","architectures":["BertForSequenceClassification"],"id2label":{"0":"no","1":"yes"}})");
    write(dir / "onnx/model.onnx", "x");

    StopSource stop;
    int        runs    = 0;
    auto       backend = std::make_shared<FakeBackend>();
    backend->graphs["model"] = { { info("input_ids", DType::i64, { -1, -1 }), info("attention_mask", DType::i64, { -1, -1 }) },
                                 { info("logits", DType::f32, { -1, 2 }) },
                                 [&](const ValueMap & in) {
                                     ++runs;
                                     throw_if_stopped();
                                     return ValueMap{ { "logits", make_value(Tensor(DType::f32, { in.at("input_ids")->shape()[0], 2 })) } };
                                 } };
    const auto                  classify = pipeline<TextClassification>(dir, backend);
    TextClassification::Options options;
    options.stop = stop.token();
    CHECK(classify->run({ "a b" }, options).size() == 1 && runs == 1);
    stop.request();
    bool thrown = false;
    try {
        classify->run({ "a b" }, options);
    } catch (const Cancelled &) {
        thrown = true;
    }
    CHECK(thrown && runs == 1);
    CHECK(classify->run({ "a b" }).size() == 1 && runs == 2); // and it still works
    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    test_token();
    test_tasks();
    std::printf("ok\n");
}
