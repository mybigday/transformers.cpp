// The registry and the text tasks, with a fake backend: no runtime or real model needed.
#include "check.h"
#include "transformers/conversation.h"
#include "transformers/models.h"
#include "transformers/gtuf.h"
#include "transformers/model.h"

#include <cmath>
#include <fstream>

namespace fs = std::filesystem;
using namespace transformers;

namespace {

// Outputs numbers made from the token ids, so that results can be worked out by hand.
class FakeSession final : public Session {
public:
    explicit FakeSession(std::string output) : inputs_{ { "input_ids", DType::i64, { -1, -1 } }, { "attention_mask", DType::i64, { -1, -1 } } } {
        outputs_.push_back({ std::move(output), DType::f32, {} });
    }
    const std::vector<ValueInfo> & inputs() const override { return inputs_; }
    const std::vector<ValueInfo> & outputs() const override { return outputs_; }
    ValueMap run(const ValueMap & feeds, const std::vector<std::string> &) override {
        CHECK(feeds.size() == 2); // token_type_ids is not an input of this graph
        const Tensor  ids   = feeds.at("input_ids")->to_cpu();
        const int64_t batch = ids.shape()[0], length = ids.shape()[1];
        const bool    pooled = outputs_[0].name == "logits";
        Tensor        out(DType::f32, pooled ? Shape{ batch, 3 } : Shape{ batch, length, 2 });
        for (int64_t i = 0; i < batch; ++i) {
            if (pooled) {
                for (int64_t k = 0; k < 3; ++k) out.as<float>()[i * 3 + k] = static_cast<float>(k == ids.as<int64_t>()[i * length]);
            } else {
                for (int64_t t = 0; t < length; ++t) {
                    out.as<float>()[(i * length + t) * 2]     = static_cast<float>(ids.as<int64_t>()[i * length + t]);
                    out.as<float>()[(i * length + t) * 2 + 1] = 1;
                }
            }
        }
        return { { outputs_[0].name, make_value(out) } };
    }

private:
    std::vector<ValueInfo> inputs_, outputs_;
};

// The next token is the last one plus one. Its cache [batch, 1, length, 1] has the ids, and must be right.
class FakeDecoder final : public Session {
public:
    const std::vector<ValueInfo> & inputs() const override { return inputs_; }
    const std::vector<ValueInfo> & outputs() const override { return outputs_; }
    ValueMap run(const ValueMap & feeds, const std::vector<std::string> &) override {
        const Tensor  ids = feeds.at("input_ids")->to_cpu(), mask = feeds.at("attention_mask")->to_cpu(), past = feeds.at("past_key_values.0.key")->to_cpu();
        const int64_t batch = ids.shape()[0], count = ids.shape()[1], before = past.shape()[2], total = before + count;
        CHECK((mask.shape() == Shape{ batch, total }));
        Tensor logits(DType::f32, { batch, count, 11 }), present(DType::f32, { batch, 1, total, 1 });
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t i = 0; i < total; ++i) {
                float & cell = present.as<float>()[b * total + i];
                cell         = i < before ? past.as<float>()[b * before + i] : static_cast<float>(ids.as<int64_t>()[b * count + i - before]);
                if (i >= before) logits.as<float>()[(b * count + i - before) * 11 + (static_cast<int64_t>(cell) + 1) % 11] = 1;
            }
        }
        ++runs;
        tokens += count;
        return { { "logits", make_value(logits) }, { "present.0.key", make_value(present) } };
    }
    static inline int64_t runs = 0, tokens = 0;

private:
    std::vector<ValueInfo> inputs_{ info("input_ids", DType::i64, { -1, -1 }), info("attention_mask", DType::i64, { -1, -1 }), info("past_key_values.0.key", DType::f32, { -1, 1, -1, 1 }) };
    std::vector<ValueInfo> outputs_{ info("logits", DType::f32, { -1, -1, 11 }), info("present.0.key", DType::f32, { -1, 1, -1, 1 }) };

    static ValueInfo info(const char * name, DType dtype, Shape shape) {
        ValueInfo v;
        v.name  = name;
        v.dtype = dtype;
        v.shape = std::move(shape);
        return v;
    }
};

class FakeBackend final : public Backend {
public:
    std::string              output = "last_hidden_state";
    std::vector<std::string> loaded;

    std::string name() const override { return "fake"; }
    std::string version() const override { return "0"; }
    std::unique_ptr<Session> load(const ModelSource & source, const std::string & file, const SessionOptions &) override {
        source.get(file);
        loaded.push_back(file);
        if (output == "decoder") return std::make_unique<FakeDecoder>();
        return std::make_unique<FakeSession>(output);
    }
};

void write(const fs::path & path, const std::string & text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

const char kTokenizer[] = R"({"added_tokens":[],"pre_tokenizer":{"type":"WhitespaceSplit"},
    "model":{"type":"WordLevel","unk_token":"zero","vocab":{"zero":0,"one":1,"two":2,"three":3,"pad":9}}})";

struct Shout {
    static constexpr const char * name = "shout";
    using Input                        = std::string;
    struct Options {};
    using Output = std::string;
};
struct Impl final : Pipeline<Shout> {
    std::vector<std::string> run_all(const std::vector<std::string> & in, const Shout::Options &) override {
        std::vector<std::string> out;
        for (const auto & s : in) out.push_back(s + "!");
        return out;
    }
};
class Constant final : public SequenceClassificationModel {
public:
    Tensor logits(const ValueMap &) override { return Tensor::from<float>(DType::f32, { 1, 2 }, { 0, 1 }); }
};

struct Always final : Pipeline<TextClassification> {
    std::vector<Output> run_all(const std::vector<Input> & in, const Options &) override { return std::vector<Output>(in.size(), Output{ { "mine", 1 } }); }
};

} // namespace

int main() {
    TempDir    tmp;
    const auto dir = tmp.path;
    write(dir / "tokenizer.json", kTokenizer);
    write(dir / "tokenizer_config.json", R"({"pad_token":"pad","model_max_length":3})");
    write(dir / "config.json", R"({"model_type":"fake","architectures":["FakeModel"]})");
    write(dir / "onnx" / "model_q4.onnx", "");
    write(dir / "onnx" / "model_quantized.onnx", "");
    const auto backend = std::make_shared<FakeBackend>();

    { // features, padding is left out
        auto                       p = pipeline<FeatureExtraction>(dir, backend);
        FeatureExtraction::Options o;
        const auto                 all = p->run_batch({ "one two three", "two" });
        CHECK((all[0].shape() == Shape{ 3, 2 }) && (all[1].shape() == Shape{ 1, 2 }));
        o.pooling       = FeatureExtraction::Pooling::mean;
        const auto mean = p->run_batch({ "one two three", "three" }, o);
        CHECK(mean[0].shape() == Shape{ 2 } && mean[0].as<float>()[0] == 2 && mean[1].as<float>()[0] == 3);
        o.pooling = FeatureExtraction::Pooling::last_token;
        CHECK(p->run_batch({ "one two three", "one two" }, o)[1].as<float>()[0] == 2);
        CHECK(p->run("one two three one one", o).as<float>()[0] == 3); // truncated
        o.pooling   = FeatureExtraction::Pooling::cls;
        o.normalize = true;
        CHECK(std::abs(p->run("three one", o).as<float>()[0] - 3 / std::sqrt(10.0f)) < 1e-6f);
        CHECK(p->run_batch({}).empty());
        CHECK_ERROR(p->run(""), "no tokens");
        CHECK(backend->loaded == std::vector<std::string>{ "onnx/model_quantized.onnx" });
    }

    // No two built-in implementations of a task may match one model. Add what a new one matches.
    for (const char * architecture : { "FakeModel", "BertModel", "BertForSequenceClassification", "WhisperForConditionalGeneration", "LlamaForCausalLM" }) {
        write(dir / "config.json", nlohmann::json{ { "architectures", { architecture } } }.dump());
        const auto         registry = std::make_shared<const Registry>(Registry::builtin());
        const ModelContext context(open_model(dir), backend, {}, registry);
        CHECK(registry->matching<FeatureExtraction>(context).size() == registry->matching<TextModel>(context).size());
        CHECK(registry->matching<TextGeneration>(context).size() == registry->matching<CausalLanguageModel>(context).size());
        CHECK(registry->matching<TextModel>(context).size() <= 1 && registry->matching<CausalLanguageModel>(context).size() <= 1);
        CHECK(registry->matching<TextClassification>(context).size() == (std::string(architecture) == "BertForSequenceClassification" ? 1 : 0));
    }
    write(dir / "config.json", R"({"model_type":"fake","architectures":["FakeModel"]})");

    // Choosing the model
    CHECK_ERROR(pipeline<TextClassification>(dir, backend), "no implementation of text-classification for this model (model_type 'fake'); tried: sequence classification model");
    LoadOptions options;
    options.dtype = "q4";
    pipeline<FeatureExtraction>(dir, backend, options);
    CHECK(backend->loaded.back() == "onnx/model_q4.onnx");
    options.dtype = "fp16";
    CHECK_ERROR(pipeline<FeatureExtraction>(dir, backend, options), "only as q8, q4");
    options.dtype = "q5";
    CHECK_ERROR(pipeline<FeatureExtraction>(dir, backend, options), "unknown dtype");
    options           = {};
    options.subfolder = "chip";
    CHECK_ERROR(pipeline<FeatureExtraction>(dir, backend, options), "no graph 'chip/model.onnx'");
    {
        const auto other = tmp.path / "other";
        write(other / "config.json", R"({"model_type":"fake","architectures":["FakeModel"]})");
        write(other / "model.tflite", "x");
        CHECK_ERROR(pipeline<FeatureExtraction>(other, backend), "the model has no graph for the backend 'fake', which loads .onnx files; it has only .tflite");
    }

    { // classification
        write(dir / "config.json", R"({"architectures":["FakeForSequenceClassification"],"id2label":{"0":"a","1":"b"}})");
        backend->output              = "logits";
        auto                        p = pipeline<TextClassification>(dir, backend);
        const auto                  best = p->run("one");
        CHECK(best.size() == 1 && best[0].label == "b" && std::abs(best[0].score - std::exp(1.0f) / (std::exp(1.0f) + 2)) < 1e-6f);
        TextClassification::Options all;
        all.top_k         = 0;
        const auto labels = p->run("two", all);
        CHECK(labels.size() == 3 && labels[0].label == "LABEL_2" && labels[1].label == "a");
        write(dir / "config.json", R"({"architectures":["FakeForSequenceClassification"],"problem_type":"multi_label_classification"})");
        CHECK(std::abs(pipeline<TextClassification>(dir, backend)->run("one")[0].score - 1 / (1 + std::exp(-1.0f))) < 1e-6f);
    }

    { // text generation
        const auto letters = tmp.path / "letters";
        write(letters / "config.json", R"({"architectures":["FakeForCausalLM"],"eos_token_id":10,"max_position_embeddings":12})");
        write(letters / "generation_config.json", R"({"eos_token_id":[9,10],"max_new_tokens":4,"_from_model_config":true})");
        write(letters / "tokenizer_config.json", R"({"chat_template":"{{ messages[0].content }}{% if add_generation_prompt %}b{% endif %}"})");
        write(letters / "tokenizer.json", R"({"pre_tokenizer":{"type":"Split","pattern":{"Regex":"."},"behavior":"Isolated"},"decoder":{"type":"Fuse"},
            "model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7,"i":8,"j":9,"k":10}}})");
        write(letters / "onnx" / "model_quantized.onnx", "");
        backend->output  = "decoder";
        const auto                p = pipeline<TextGeneration>(letters, backend);
        TextGeneration::Options   o;
        auto                      out = p->run("ab", o);
        CHECK(out.text == "cdef" && out.finish == FinishReason::length && out.prompt_tokens == 2 && (out.ids == std::vector<int64_t>{ 2, 3, 4, 5 }));
        CHECK(p->run(Prompt::chat(R"([{"role":"user","content":"a"}])"), o).text == "cdef");
        o.max_new_tokens = 100;
        out              = p->run("ab", o);
        CHECK(out.text == "cdefghi" && out.finish == FinishReason::stop); // j ends it
        o.eos_token_id = std::vector<int64_t>{};
        CHECK(p->run("ab", o).text == "cdefghijka"); // as long as the model can
        CHECK_ERROR(p->run("aaaaaaaaaaaaa", o), "13 tokens, but the model takes only 12");
        o.eos_token_id.reset();
        CHECK_ERROR(p->run("", o), "no tokens");
        CHECK(p->run_batch({}, o).empty());

        // A stop string is never shown, not even its beginning; what only looked like one is.
        std::vector<std::string> shown(3);
        o.on_token = [&](const TextGeneration::Token & t) {
            shown[t.input] += t.text + "|";
            return true;
        };
        o.stop_strings = { "fgh", "dx" };
        out            = p->run("ab", o);
        CHECK(out.text == "cde" && out.finish == FinishReason::stop && shown[0] == "c||de||||");
        o.stop_strings = { "hiz" };
        shown[0].clear();
        CHECK(p->run("ab", o).text == "cdefghi" && shown[0] == "c|d|e|f|g|||hi|");
        o.stop_strings = { "" };
        CHECK_ERROR(p->run("ab", o), "a stop string is empty");
        o.stop_strings.clear();

        // Inputs of different lengths, of which one is cancelled
        shown.assign(3, "");
        o.on_token = [&](const TextGeneration::Token & t) {
            shown[t.input] += t.text;
            return shown[t.input] != "ef";
        };
        const auto all = p->run_batch({ "a", "abcd", "bc" }, o);
        CHECK(all[0].text == "bcdefghi" && all[1].text == "ef" && all[1].finish == FinishReason::cancelled && all[2].text == "defghi");
        for (size_t i = 0; i < 3; ++i) CHECK(shown[i] == all[i].text);
        o.on_token = nullptr;

        // The message of a chat, and what happens in it
        const auto  chat = Prompt::chat(R"([{"role":"user","content":"a"}])");
        std::string events;
        o.on_event = [&](size_t input, const ResponseEvent & e) {
            using Type = ResponseEvent::Type;
            events += std::to_string(input) + e.field[0] + (e.type == Type::open ? "(" : e.type == Type::chunk ? e.text : ")") + " ";
            return e.text != "h";
        };
        out = p->run(chat, o); // nothing says how to read it
        CHECK(out.message == R"({"role":"assistant","content":"cdefgh"})" && out.finish == FinishReason::cancelled && events == "0c( 0cc 0cd 0ce 0cf 0cg 0ch "); // none after that
        o.on_event = nullptr;
        CHECK(p->run("ab", o).message.empty());
        ChatOptions go_on;
        go_on.continue_final_message = true;
        CHECK(p->run(Prompt::chat(R"([{"role":"assistant","content":"ab"}])", go_on), o).message == R"({"role":"assistant","content":"abcdefghi"})");
        const std::string fields = R"("reasoning_content":{"open":"c","close":"e"},"content":{"close":"j"}}})";
        o.response_template      = R"({"defaults":{"role":"assistant"},"start_anchor":"b","fields":{)" + fields;
        out                      = p->run(chat, o);
        CHECK(out.text == "cdefghi" && out.message == R"({"role":"assistant","reasoning_content":"d","content":"fghi"})" && out.message_error.empty());
        o.stop_strings = { "gh" };
        const auto two = p->run_batch({ chat, "ab" }, o);
        CHECK(two[0].message == R"({"role":"assistant","reasoning_content":"d","content":"f"})" && two[1].message.empty());
        o.stop_strings.clear();
        // What cannot be read is still in the text.
        o.response_template = R"({"defaults":{"role":"assistant"},"start_anchor":"b","fields":{"tool_calls":{"open":"e","close":"g","content":"json"},"content":{}}})";
        out                 = p->run(chat, o);
        CHECK(out.text == "cdefghi" && out.message == R"({"role":"assistant","content":"cd"})" && out.message_error.find("not JSON") == 0);
        o.response_template = "{";
        CHECK_ERROR(p->run(chat, o), "invalid response template");
        o.response_template.clear();

        // Images are for other tasks.
        CHECK_ERROR(p->run(Prompt::chat(R"([{"role":"user","content":[{"type":"text","text":"a"},{"type":"image"}]}])")), "use image-text-to-text or any-to-any");

        Conversation talk;
        talk.user("a");
        CHECK(p->run(talk, o).message == p->run(chat, o).message);
        talk.user({ Image(), "a" });
        CHECK_ERROR(p->run(talk, o), "a part with image");

        // Models that do not say how to read their messages, but whose format is known
        for (const char * type : { "qwen3", "qwen3_5", "gemma4" }) {
            write(letters / "config.json", std::string(R"({"model_type":")") + type + R"(","architectures":["FakeForCausalLM"],"eos_token_id":10,"max_position_embeddings":12})");
            const auto message = pipeline<TextGeneration>(letters, backend)->run(chat);
            CHECK(message.message == R"({"role":"assistant","content":"abcdef"})" && message.message_error.empty()); // no anchor: with the prompt
        }

        // Only what is new runs, when there is a cache.
        o.cache             = std::make_shared<DecoderCache>();
        FakeDecoder::tokens = 0;
        CHECK(p->run("ab", o).text == "cdefghi" && FakeDecoder::tokens == 9 && o.cache->length() == 9);
        CHECK(p->run("abcdefghia", o).text == "bc" && o.cache->reused() == 9 && FakeDecoder::tokens == 11);
        CHECK(p->run("abda", o).text == "bcdefghi" && o.cache->reused() == 2);
        CHECK_ERROR(p->run_batch({ "a", "b" }, o), "one text at a time");
        o.cache.reset();

        // Processors of an application
        o.logits_processors = { [](const GenerationContext & c) {
            struct Skip final : LogitsProcessor {
                void process(const std::vector<int64_t> &, float * logits, size_t) override { logits[5] = -1, logits[6] += 0.5f; }
            };
            CHECK(c.tokenizer && c.eos_token_id.size() == 2 && c.prompt.size() == 2);
            return std::make_shared<Skip>();
        } };
        CHECK(p->run("ab", o).text == "cdeghi");
        o.num_beams = 2;
        CHECK_ERROR(p->run("ab", o), "keep state");
        o.num_beams.reset();
        backend->output = "logits";
    }

    { // an application adds a model, and a task of its own
        CHECK_ERROR(pipeline<Shout>(dir, backend), "no implementation of shout");
        Registry registry = Registry::builtin();
        registry.add<Shout>({ "shout", [](const ModelContext &) { return true; }, [](ModelContext &) { return std::make_unique<Impl>(); } });
        registry.add<TextClassification>({ "mine", [](const ModelContext & c) { return c.config().contains("problem_type"); }, [](ModelContext &) { return std::make_unique<Always>(); } });
        CHECK(pipeline<Shout>(dir, backend, {}, &registry)->run("hey") == "hey!");
        CHECK(pipeline<TextClassification>(dir, backend, {}, &registry)->run("x")[0].label == "mine");

        // or only the model, for the pipeline that there is
        Registry models = Registry::builtin();
        models.add<SequenceClassificationModel>({ "constant", [](const ModelContext &) { return true; }, [](ModelContext &) { return std::make_unique<Constant>(); } });
        CHECK(pipeline<TextClassification>(dir, backend, {}, &models)->run("one")[0].label == "LABEL_1");
    }

    { // chat templates, from each place that a model can have them in
        const std::string chat = R"([{"role":"user","content":"Hi"}])";
        const auto        text = [&](const std::string & name = "") {
            ChatOptions o;
            o.chat_template = name;
            return load_tokenizer(*open_model(dir))->apply_chat_template(chat, o);
        };
        CHECK(!load_tokenizer(*open_model(dir))->has_chat_template());
        write(dir / "tokenizer_config.json", R"({"chat_template":"config"})");
        CHECK(text() == "config");
        write(dir / "chat_template.json", R"({"chat_template":"processor"})");
        CHECK(text() == "processor");
        write(dir / "chat_template.jinja", "{{ messages[0].content }} file");
        write(dir / "additional_chat_templates" / "rag.jinja", "rag");
        CHECK(text() == "Hi file" && text("rag") == "rag");
        const auto packed = tmp.path / "packed" / "model.gtuf";
        fs::create_directories(packed.parent_path());
        gtuf::pack(*open_model(dir), packed);
        CHECK(load_tokenizer(*open_model(packed))->apply_chat_template(chat) == "Hi file");
    }

    fs::remove(dir / "tokenizer.json");
    CHECK_ERROR(pipeline<TextClassification>(dir, backend), "no file 'tokenizer.json'");
    std::puts("ok");
}
