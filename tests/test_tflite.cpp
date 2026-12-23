// Repos with .tflite graphs, whose inputs and outputs are not those of ONNX exports: names, shapes, layouts and types. With a fake
// backend, so that no runtime is needed.
#include "fake_backend.h"
#include "models/common/tflite_graph.h"
#include "transformers/pipeline.h"

#include <cmath>

namespace fs = std::filesystem;
using namespace transformers;
using nlohmann::json;

namespace {

const char kTokenizer[] = R"({"added_tokens":[{"id":8,"content":"[END]","special":true}],"pre_tokenizer":{"type":"WhitespaceSplit"},
    "post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"[END]","type_id":0}}],"pair":[],
        "special_tokens":{"[END]":{"id":"[END]","ids":[8],"tokens":["[END]"]}}},
    "model":{"type":"WordLevel","unk_token":"zero","vocab":{"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"pad":7}}})";
const char kPlain[] = R"({"added_tokens":[],"pre_tokenizer":{"type":"WhitespaceSplit"},"model":{"type":"WordLevel","unk_token":"zero","vocab":{"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"pad":7}}})";

json config(const char * architecture, json more = json::object()) {
    more["architectures"] = { architecture };
    return more;
}

std::shared_ptr<Session> adapt(Graph graph, const json & config, const char * stem = "model") {
    return adapt_tflite_graph(std::make_shared<FakeSession>(std::move(graph)), config, stem);
}

std::vector<std::string> names(const std::vector<ValueInfo> & infos) {
    std::vector<std::string> out;
    for (const auto & v : infos) out.push_back(v.name);
    return out;
}
using Names = std::vector<std::string>;

ValueMap nothing(const ValueMap &) { return {}; }

ValuePtr ids(Shape shape, const std::vector<int64_t> & values) { return make_value(Tensor::from(DType::i64, std::move(shape), values)); }

std::vector<float> floats(const ValuePtr & value) {
    const Tensor t = value->to_cpu();
    CHECK(t.dtype() == DType::f32);
    return std::vector<float>(t.as<float>(), t.as<float>() + t.count());
}

void test_names() {
    const auto i = [](const char * name) { return info(name, DType::i32, { 1, 8 }); };
    const auto f = [](const char * name, Shape shape) { return info(name, DType::f32, std::move(shape)); };
    // As converters write them, in any order
    auto g = adapt({ { i("args_1"), i("args_0"), i("args_2") }, { f("output_0", { 1, 2 }) }, nothing }, config("BertForSequenceClassification"));
    CHECK((names(g->inputs()) == Names{ "attention_mask", "input_ids", "token_type_ids" } && names(g->outputs()) == Names{ "logits" }));
    g = adapt({ { i("serving_default_input_ids:0"), i("serving_default_input_mask:0") }, { f("StatefulPartitionedCall:0", { 1, 2 }) }, nothing }, config("BertForSequenceClassification"));
    CHECK((names(g->inputs()) == Names{ "input_ids", "attention_mask" } && names(g->outputs()) == Names{ "logits" }));
    g = adapt({ { i("input_1") }, { f("Identity_1", { 1, 8 }), f("Identity", { 1, 8 }) }, nothing }, config("BertForQuestionAnswering"));
    CHECK((names(g->inputs()) == Names{ "input_ids" } && names(g->outputs()) == Names{ "end_logits", "start_logits" }));
    g = adapt({ { i("input_1") }, { f("pooled", { 1, 16 }), f("states", { 1, 8, 16 }) }, nothing }, config("BertModel"));
    CHECK((names(g->outputs()) == Names{ "pooler_output", "last_hidden_state" }));
    g = adapt({ { f("x", { 1, 3, 32, 32 }) }, { f("boxes", { 1, 5, 4 }), f("classes", { 1, 5, 7 }) }, nothing }, config("DetrForObjectDetection"));
    CHECK((names(g->inputs()) == Names{ "pixel_values" } && names(g->outputs()) == Names{ "pred_boxes", "logits" }));
    g = adapt({ { f("x", { 1, 80, 300 }) }, { f("y", { 1, 150, 16 }) }, nothing }, config("WhisperForConditionalGeneration"), "encoder_model");
    CHECK((names(g->inputs()) == Names{ "input_features" } && names(g->outputs()) == Names{ "last_hidden_state" }));
    // Good names stay, whatever their order is.
    g = adapt({ { i("input_ids") }, { f("end_logits", { 1, 8 }), f("start_logits", { 1, 8 }) }, nothing }, config("BertForQuestionAnswering"));
    CHECK((names(g->outputs()) == Names{ "end_logits", "start_logits" }));

    // Nothing says which one is which, so there is no guess.
    g = adapt({ { i("input_1"), i("input_2") }, { f("StatefulPartitionedCall:0", { 1, 8 }), f("StatefulPartitionedCall:1", { 1, 8 }) }, nothing }, config("BertForQuestionAnswering"));
    CHECK((names(g->inputs()) == Names{ "input_1", "input_2" } && names(g->outputs()) == Names{ "StatefulPartitionedCall:0", "StatefulPartitionedCall:1" }));

    // Graphs with a cache, and tables of embeddings, are not for this.
    const auto cached = std::make_shared<FakeSession>(Graph{ { i("tokens"), f("kv_cache_k_0", { 1, 1, 8, 1 }) }, { f("logits", { 1, 1, 8 }) }, nothing });
    const auto table  = std::make_shared<FakeSession>(Graph{ { info("token_ids", DType::i32, { 1, 1 }) }, { f("embeddings", { 1, 1, 8 }) }, nothing });
    CHECK(adapt_tflite_graph(cached, config("GemmaForCausalLM"), "model") == cached && adapt_tflite_graph(table, config("GemmaForCausalLM"), "embed_tokens") == table);
}

// Texts of any length and number in a graph for one text of 6 tokens
void test_shapes() {
    int   runs  = 0;
    Graph graph{ { info("args_0", DType::i32, { 1, 6 }), info("args_1", DType::f32, { 1, 6 }) }, { info("output_0", DType::f32, { 1, 6, 6 }), info("output_1", DType::f32, { 1, 6 }) }, {} };
    graph.run = [&](const ValueMap & in) {
        ++runs;
        const Tensor id = in.at("args_0")->to_cpu(), mask = in.at("args_1")->to_cpu();
        Tensor       states(DType::f32, { 1, 6, 6 }), pooled(DType::f32, { 1, 6 });
        for (int t = 0; t < 6; ++t) {
            CHECK((mask.as<float>()[t] == 0) == (id.as<int32_t>()[t] == 7)); // the padding token is masked
            states.as<float>()[t * 6] = static_cast<float>(id.as<int32_t>()[t]);
            pooled.as<float>()[t]     = static_cast<float>(10 * id.as<int32_t>()[0] + t);
        }
        return ValueMap{ { "output_0", make_value(states) }, { "output_1", make_value(pooled) } };
    };
    const auto g = adapt(graph, config("BertModel", { { "pad_token_id", 7 } }));
    CHECK(text_length_of(*g) == 6 && (g->input_info("input_ids").shape == Shape{ -1, -1 }));
    const auto out = g->run({ { "input_ids", ids({ 2, 3 }, { 1, 2, 3, 4, 5, 7 }) }, { "attention_mask", ids({ 2, 3 }, { 1, 1, 1, 1, 1, 0 }) } });
    CHECK(runs == 2 && (out.at("last_hidden_state")->shape() == Shape{ 2, 3, 6 }));
    const auto states = floats(out.at("last_hidden_state")), pooled = floats(out.at("pooler_output"));
    for (int i = 0; i < 6; ++i) CHECK(states[i * 6] == (i < 5 ? i + 1 : 7));
    CHECK((pooled == std::vector<float>{ 10, 11, 12, 13, 14, 15, 40, 41, 42, 43, 44, 45 })); // of the same size as the length, but not by token
    CHECK_ERROR(g->run({ { "input_ids", ids({ 1, 7 }, std::vector<int64_t>(7, 1)) }, { "attention_mask", ids({ 1, 7 }, std::vector<int64_t>(7, 1)) } }), "the text has 7 tokens, and the graph takes 6");

    // One image and three texts
    Graph clip{ { info("input_ids", DType::i32, { 1, 4 }), info("pixel_values", DType::f32, { 1, 3, 2, 2 }) }, { info("logits_per_image", DType::f32, { 1, 1 }) }, {} };
    clip.run = [](const ValueMap & in) { return ValueMap{ { "logits_per_image", make_value(Tensor::from<float>(DType::f32, { 1, 1 }, { static_cast<float>(in.at("input_ids")->to_cpu().as<int32_t>()[0]) })) } }; };
    const auto fits = adapt(clip, config("CLIPModel"))->run({ { "input_ids", ids({ 3, 1 }, { 4, 5, 6 }) }, { "pixel_values", make_value(Tensor(DType::f32, { 1, 3, 2, 2 })) } }).at("logits_per_image");
    CHECK((fits->shape() == Shape{ 1, 3 } && floats(fits) == std::vector<float>{ 4, 5, 6 }));

    // Encoder states cannot be padded when the decoder does not know where they end.
    const auto no_mask = adapt({ { info("decoder_input_ids", DType::i32, { 1, 4 }), info("encoder_hidden_states", DType::f32, { 1, 6, 2 }) }, { info("logits", DType::f32, { 1, 4, 8 }) }, nothing },
                               config("T5ForConditionalGeneration"), "decoder_model");
    CHECK_ERROR(no_mask->run({ { "input_ids", ids({ 1, 1 }, { 1 }) }, { "cache_position", ids({ 1 }, { 0 }) }, { "past_key_values.0.key", ids({ 1, 1, 4, 1 }, { 0, 0, 0, 0 }) }, { "encoder_hidden_states", make_value(Tensor(DType::f32, { 1, 3, 2 })) } }, {}),
                "takes 6 encoder states without a mask");
}

// Channels last and whole numbers, as in graphs for phones
void test_layout() {
    const Quantization scale{ 0.5f, 10 };
    Graph              graph{ { info("inputs", DType::u8, { 1, 5, 4, 3 }, scale) }, { info("Identity", DType::i8, { 1, 5, 4, 2 }, Quantization{ 0.25f, 1 }) }, {} };
    graph.run = [](const ValueMap & in) {
        const Tensor x = in.at("inputs")->to_cpu();
        Tensor       y(DType::i8, { 1, 5, 4, 2 });
        for (int p = 0; p < 20; ++p) {
            for (int c = 0; c < 3; ++c) CHECK(x.as<uint8_t>()[p * 3 + c] == 10 + 2 * (p + 20 * c)); // the pixel p of channel c
            y.as<int8_t>()[p * 2]     = static_cast<int8_t>(1 + p);
            y.as<int8_t>()[p * 2 + 1] = static_cast<int8_t>(1 - p);
        }
        return ValueMap{ { "Identity", make_value(y) } };
    };
    const auto g = adapt(graph, config("SegformerForSemanticSegmentation", { { "id2label", { { "0", "a" }, { "1", "b" } } } }));
    CHECK((g->input_info("pixel_values").shape == Shape{ -1, 3, 5, 4 }) && g->input_info("pixel_values").dtype == DType::f32 && !g->input_info("pixel_values").quantization);
    Tensor pixels(DType::f32, { 1, 3, 5, 4 });
    for (int i = 0; i < 60; ++i) pixels.as<float>()[i] = static_cast<float>(i);
    const auto out = g->run({ { "pixel_values", make_value(pixels) } }).at("logits");
    CHECK((out->shape() == Shape{ 1, 2, 5, 4 }));
    CHECK_ERROR(g->run({ { "pixel_values", make_value(Tensor(DType::f32, { 1, 3, 6, 4 })) } }), "the graph takes images of 4x5 pixels, and preprocessor_config.json makes them 4x6");
    const auto x = floats(out);
    for (int p = 0; p < 20; ++p) CHECK(x[p] == 0.25f * static_cast<float>(p) && x[20 + p] == -0.25f * static_cast<float>(p));
}

// Whole pipelines, from repos on disk
void test_pipelines(const fs::path & dir) {
    const auto backend = std::make_shared<FakeBackend>();
    backend->extension = ".tflite";

    // The score is by the last token that is not padding: a text that is cut keeps its end token.
    Graph & classifier = backend->graphs["4-fp16"] = Graph{ { info("input_1", DType::i32, { 1, 4 }) }, { info("Identity", DType::f32, { 1, 2 }) }, {} };
    classifier.run     = [](const ValueMap & in) {
        const Tensor id = in.at("input_1")->to_cpu();
        int          last = 3;
        while (last && id.as<int32_t>()[last] == 7) --last;
        return ValueMap{ { "Identity", make_value(Tensor::from<float>(DType::f32, { 1, 2 }, { id.as<int32_t>()[last] == 8 ? 9.f : 0.f, static_cast<float>(id.as<int32_t>()[0]) })) } };
    };
    write(dir / "text/config.json", config("BertForSequenceClassification", { { "pad_token_id", 7 }, { "id2label", { { "0", "ended" }, { "1", "other" } } } }).dump());
    write(dir / "text/tokenizer.json", kTokenizer);
    write(dir / "text/tokenizer_config.json", R"({"pad_token":"pad","model_max_length":512})");
    write(dir / "text/4-fp16.tflite", "x");
    const auto classify = pipeline<TextClassification>(dir / "text", backend);
    const auto labels   = classify->run_batch({ TextInput{ "one two" }, TextInput{ "one two three four five six" } }, {});
    CHECK(labels.size() == 2 && labels[0][0].label == "ended" && labels[1][0].label == "ended");
    LoadOptions options;
    options.dtype = "q8";
    CHECK_ERROR(pipeline<TextClassification>(dir / "text", backend, options), "is not available as q8, only as fp16");
    options.dtype = "fp16";
    pipeline<TextClassification>(dir / "text", backend, options);
    write(dir / "text/8-fp16.tflite", "x");
    CHECK_ERROR(pipeline<TextClassification>(dir / "text", backend), "are both the fp16 graph");

    // A graph that does the pooling itself, with a config that says little, or none
    Graph & sentence = backend->graphs["any_name"] = Graph{ { info("args_0", DType::i32, { 1, 4 }), info("args_1", DType::i32, { 1, 4 }) }, { info("output_0", DType::f32, { 1, 2 }) }, {} };
    sentence.run     = [](const ValueMap & in) {
        return ValueMap{ { "output_0", make_value(Tensor::from<float>(DType::f32, { 1, 2 }, { 3.f * static_cast<float>(in.at("args_0")->to_cpu().as<int32_t>()[0]), 4.f })) } };
    };
    write(dir / "sentence/any_name.tflite", "x");
    CHECK_ERROR(pipeline<FeatureExtraction>(dir / "sentence", backend), "the model has no config.json, tokenizer.json or preprocessor_config.json: copy the JSON files");
    write(dir / "sentence/tokenizer.json", kTokenizer);
    CHECK_ERROR(pipeline<TextClassification>(dir / "sentence", backend), "the model has no config.json: copy the JSON files");
    for (const bool with_config : { false, true }) {
        if (with_config) write(dir / "sentence/config.json", config("BertModel").dump());
        FeatureExtraction::Options o;
        const auto                 embed = pipeline<FeatureExtraction>(dir / "sentence", backend);
        const auto                 raw   = embed->run_batch({ TextInput{ "one" }, TextInput{ "two" } }, o);
        CHECK(raw.size() == 2 && (raw[0].shape() == Shape{ 2 }) && raw[0].as<float>()[1] == 4 && raw[1].as<float>()[0] == 2 * raw[0].as<float>()[0]);
        o.normalize       = true;
        o.pooling         = FeatureExtraction::Pooling::mean;
        const Tensor unit = embed->run(TextInput{ "one" }, o);
        CHECK(std::abs(unit.as<float>()[0] * unit.as<float>()[0] + unit.as<float>()[1] * unit.as<float>()[1] - 1) < 1e-5);
    }
    write(dir / "sentence/other_name.tflite", "x");
    CHECK_ERROR(pipeline<FeatureExtraction>(dir / "sentence", backend), "to where it is: any_name.tflite, other_name.tflite");

    write(dir / "deep/config.json", config("BertForSequenceClassification").dump());
    write(dir / "deep/tokenizer.json", kTokenizer);
    write(dir / "deep/tflite/any_name.tflite", "x");
    CHECK_ERROR(pipeline<TextClassification>(dir / "deep", backend), "its graphs are not in '': set LoadOptions::subfolder to 'tflite'");

    // A decoder without a cache: the next token is the sum of all before it.
    for (const int64_t length : { 8, -1 }) {
        size_t  calls   = 0;
        Graph & decoder = backend->graphs["model"] = Graph{ { info("input_1", DType::i32, { length > 0 ? 1 : -1, length }) }, { info("Identity", DType::f32, { length > 0 ? 1 : -1, length, 8 }) }, {} };
        decoder.run     = [&](const ValueMap & in) {
            ++calls;
            const Tensor id = in.at("input_1")->to_cpu();
            const auto   rows = id.shape()[0], n = id.shape()[1];
            Tensor       out(DType::f32, { rows, n, 8 });
            for (int64_t r = 0; r < rows; ++r) {
                int32_t sum = 0;
                for (int64_t t = 0; t < n; ++t) out.as<float>()[(r * n + t) * 8 + (sum += id.as<int32_t>()[r * n + t]) % 7] = 1;
            }
            return ValueMap{ { "Identity", make_value(out) } };
        };
        const auto repo = dir / ("decoder" + std::to_string(length));
        write(repo / "config.json", config("GPT2LMHeadModel", { { "n_positions", 32 } }).dump());
        write(repo / "tokenizer.json", kPlain);
        write(repo / "model.tflite", "x");
        const auto              generate = pipeline<TextGeneration>(repo, backend);
        TextGeneration::Options o;
        o.max_new_tokens = 4;
        CHECK(generate->run("one two", o).text == " three six five three"); // sums 3, 6, 12, 17, of which the rest by 7 counts
        CHECK(calls == 4);
        o.cache = std::make_shared<DecoderCache>();
        generate->run("one two", o);
        CHECK(generate->run("one two three one", o).text == " zero zero zero zero" && o.cache->reused() > 0);
        o.cache.reset();
        o.num_beams = 2;
        CHECK(generate->run("one two", o).text == " three six five three");
        o.num_beams.reset();
        const auto all = generate->run_batch({ "one two", "three", "two one" }, o);
        CHECK(all[0].text == " three six five three" && all[1].text == " three six five three" && all[2].text == all[0].text);
        o.max_new_tokens = 20;
        if (length > 0) CHECK(generate->run("one two", o).ids.size() <= 7); // the last one is not read again
    }
}

} // namespace

int main() {
    const auto dir = fs::temp_directory_path() / "tfcpp_test_tflite";
    fs::remove_all(dir);
    test_names();
    test_shapes();
    test_layout();
    test_pipelines(dir);
    fs::remove_all(dir);
    std::puts("ok");
}
