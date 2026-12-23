// The text tasks, with graphs that are functions here: no runtime or real model needed.
#include "check.h"
#include "fake_backend.h"
#include "nlohmann/json.hpp"
#include "transformers/pipeline.h"

#include <algorithm>
#include <cmath>

namespace fs = std::filesystem;
using namespace transformers;

namespace {

const auto backend = std::make_shared<FakeBackend>();

// Letters are tokens, and # goes on with a word: "a#b c" has the words "ab" and "c".
const std::vector<std::string> kTokens{ "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c", "d", "##a", "##b", "##c", "##s" };

void make_model(const fs::path & dir, nlohmann::json config, size_t max_length = 0) {
    nlohmann::json vocab, added = nlohmann::json::array();
    for (size_t i = 0; i < kTokens.size(); ++i) vocab[kTokens[i]] = i;
    for (size_t i = 1; i < 4; ++i) added.push_back({ { "id", i }, { "content", kTokens[i] }, { "special", true } });
    const auto special = [](const char * id) { return nlohmann::json{ { "SpecialToken", { { "id", id }, { "type_id", 0 } } } }; };
    const auto text    = [](const char * id, int type) { return nlohmann::json{ { "Sequence", { { "id", id }, { "type_id", type } } } }; };
    const auto ids     = [](const char * name, int id) { return nlohmann::json{ { "id", name }, { "ids", { id } }, { "tokens", { name } } }; };
    write(dir / "tokenizer.json", nlohmann::json{ { "added_tokens", added },
                                                  { "pre_tokenizer", { { "type", "WhitespaceSplit" } } },
                                                  { "decoder", { { "type", "WordPiece" }, { "prefix", "##" }, { "cleanup", false } } },
                                                  { "post_processor", { { "type", "TemplateProcessing" }, { "single", { special("[CLS]"), text("A", 0), special("[SEP]") } }, { "pair", { special("[CLS]"), text("A", 0), special("[SEP]"), text("B", 1), special("[SEP]") } }, { "special_tokens", { { "[CLS]", ids("[CLS]", 1) }, { "[SEP]", ids("[SEP]", 2) } } } } },
                                                  { "model", { { "type", "WordPiece" }, { "unk_token", "[UNK]" }, { "continuing_subword_prefix", "##" }, { "vocab", vocab } } } }.dump());
    nlohmann::json tokenizer{ { "mask_token", "[MASK]" } };
    if (max_length) tokenizer["model_max_length"] = max_length;
    write(dir / "tokenizer_config.json", tokenizer.dump());
    write(dir / "config.json", config.dump());
}

const std::vector<ValueInfo> kInputs{ info("input_ids", DType::i64, { -1, -1 }), info("attention_mask", DType::i64, { -1, -1 }) };

// A graph whose output for each token is a row made of its id.
void set_graph(const fs::path & dir, const std::vector<std::string> & outputs, size_t size, const std::function<std::vector<float>(int64_t id, size_t output)> & row) {
    write(dir / "onnx" / "model.onnx", "");
    Graph g{ kInputs, {}, [=](const ValueMap & in) {
        const Tensor ids = in.at("input_ids")->to_cpu();
        ValueMap     out;
        for (size_t o = 0; o < outputs.size(); ++o) {
            std::vector<float> values;
            for (size_t i = 0; i < ids.count(); ++i) {
                for (const float x : row(ids.as<int64_t>()[i], o)) values.push_back(x);
            }
            Shape shape = ids.shape();
            if (size > 1) shape.push_back(static_cast<int64_t>(size));
            out[outputs[o]] = make_value(Tensor::from<float>(DType::f32, shape, values));
        }
        return out;
    } };
    for (const auto & o : outputs) g.outputs.push_back(info(o, DType::f32, {}));
    backend->graphs["model"] = g;
}

bool near(double a, double b) { return std::abs(a - b) < 1e-5; }

void test_token_classification(const fs::path & dir) {
    using T = TokenClassification;
    make_model(dir, { { "architectures", { "BertForTokenClassification" } }, { "id2label", { { "0", "O" }, { "1", "B-X" }, { "2", "I-X" }, { "3", "E-X" }, { "4", "S-Y" } } } }, 8);
    // a begins an X, b goes on, c ends it, d is a Y. ##a is nothing, but not very much.
    set_graph(dir, { "logits" }, 5, [](int64_t id, size_t) {
        static const std::map<int64_t, std::vector<float>> rows{ { 4, { 0, 3, 0, 0, 0 } }, { 5, { 0, 0, 3, 0, 0 } }, { 6, { 0, 0, 0, 3, 0 } }, { 7, { 0, 0, 0, 0, 3 } }, { 8, { 2, 0, 1.9f, 0, 0 } }, { 9, { 0, 0, 3, 0, 0 } }, { 10, { 0, 0, 0, 5, 0 } } };
        const auto it = rows.find(id);
        return it == rows.end() ? std::vector<float>{ 3, 0, 0, 0, 0 } : it->second;
    });
    const auto p    = pipeline<T>(dir, backend);
    const auto show = [&](const std::string & text, T::Aggregation how) {
        T::Options o;
        o.aggregation = how;
        o.stride      = 2;
        std::string out;
        for (const auto & e : p->run(text, o)) out += e.label + "(" + e.word + ")" + std::to_string(e.start) + "-" + std::to_string(e.end) + " ";
        return out;
    };
    using A = T::Aggregation;
    CHECK(show("a b d", A::none) == "B-X(a)0-1 I-X(b)2-3 S-Y(d)4-5 ");
    CHECK(show("a b c b d d", A::simple) == "X(a b c)0-5 X(b)6-7 Y(d)8-9 Y(d)10-11 "); // c ends it, so b is another one
    CHECK(show("ab a", A::simple) == "X(ab)0-2 X(a)3-4 ");
    CHECK(show("aac", A::simple) == "X(a)0-1 X(##c)2-3 " || show("aac", A::simple) == "X(a)0-1 X(c)2-3 ");
    CHECK(show("aac", A::first) == "X(aac)0-3 " && show("aac", A::max) == "X(aac)0-3 " && show("aac", A::average) == "X(aac)0-3 ");
    // 6 tokens fit, and 2 of them are repeated
    CHECK(show("a b [UNK] a b [UNK] a b [UNK] d", A::simple) == show("a b", A::simple) + "X(a b)10-13 X(a b)20-23 Y(d)30-31 ");
    CHECK(p->run("").empty());
}

void test_question_answering(const fs::path & dir) {
    using T = QuestionAnswering;
    make_model(dir, { { "architectures", { "BertForQuestionAnswering" } } });
    // Answers begin with b and end with c; [CLS] says that there is none.
    set_graph(dir, { "start_logits", "end_logits" }, 1, [](int64_t id, size_t output) -> std::vector<float> { return { id == 1 ? 2.0f : id == (output ? 6 : 5) || id == (output ? 10 : 9) ? 6.0f : 0.0f }; });
    const auto p = pipeline<T>(dir, backend);
    T::Options o;
    auto       out = p->run({ "b c", "a a b a c a" }, o);
    CHECK(out.size() == 1 && out[0].text == "b a c" && out[0].start == 4 && out[0].end == 9 && out[0].score > 0.9f);
    o.max_answer_length = 2;
    out                 = p->run({ "a", "a a b a c a" }, o);
    CHECK(out[0].text == "b a" || out[0].text == "a c" || out[0].text == "b" || out[0].text == "c");
    o.max_answer_length = 15;
    CHECK(p->run({ "a", "aba c" }, o)[0].text == "aba c"); // the whole word
    o.align_to_words = false;
    CHECK(p->run({ "a", "aba c" }, o)[0].text == "ba c");
    o.impossible_answer = true;
    out                 = p->run({ "a", "a a" }, o);
    CHECK(out[0].text.empty() && out[0].score > 0.5f);
    // Found once in each part of a long context, so the score is the sum
    o            = {};
    o.max_length = 10;
    o.stride     = 2;
    o.top_k      = 2;
    out          = p->run({ "a", "a a b c a a a a a b c a a" }, o);
    CHECK(out[0].text == "b c" && out[0].score > 1.5f && out[0].start == 4 && out.size() == 2);
    o.top_k = 0;
    CHECK_ERROR(p->run({ "a", "a" }, o), "top_k");
}

void test_fill_mask(const fs::path & dir) {
    make_model(dir, { { "architectures", { "BertForMaskedLM" } } });
    set_graph(dir, { "logits" }, kTokens.size(), [](int64_t id, size_t) {
        std::vector<float> row(kTokens.size());
        if (id == 3) row[4] = 3, row[5] = 5, row[7] = 4;
        return row;
    });
    const auto        p = pipeline<FillMask>(dir, backend);
    FillMask::Options o;
    o.top_k        = 2;
    const auto one = p->run("a [MASK] c", o);
    CHECK(one.size() == 1 && one[0].size() == 2 && one[0][0].token == "b" && one[0][0].text == "a b c" && one[0][1].id == 7);
    const double sum = std::exp(3.0) + std::exp(5.0) + std::exp(4.0) + 9;
    CHECK(near(one[0][0].score, std::exp(5.0) / sum));
    const auto two = p->run("[MASK] c [MASK]", o);
    CHECK(two.size() == 2 && two[1][0].text == "[CLS] [MASK] c b [SEP]");
    o.targets       = { "c", "a", "ab" }; // of the last one only the first token counts, which is "a" too
    const auto some = p->run("[MASK]", o);
    CHECK(some[0].size() == 2 && some[0][0].token == "a" && near(some[0][0].score, std::exp(3.0) / sum));
    CHECK_ERROR(p->run("a b"), "no [MASK]");
}

void test_zero_shot(const fs::path & dir) {
    make_model(dir, { { "architectures", { "BertForSequenceClassification" } }, { "id2label", { { "0", "ENTAILMENT" }, { "1", "neutral" }, { "2", "contradiction" } } } });
    write(dir / "onnx" / "model.onnx", "");
    // Entailment is the number of b in the text, and contradiction is 1
    backend->graphs["model"] = { kInputs, { info("logits", DType::f32, {}) }, [](const ValueMap & in) {
        const Tensor ids = in.at("input_ids")->to_cpu();
        const auto   n   = std::count(ids.as<int64_t>(), ids.as<int64_t>() + ids.count(), 5);
        return ValueMap{ { "logits", make_value(Tensor::from<float>(DType::f32, { 1, 3 }, { static_cast<float>(n), 9, 1 })) } };
    } };
    const auto p = pipeline<ZeroShotClassification>(dir, backend);
    ZeroShotClassification::Options o;
    o.labels              = { "a", "b", "c" };
    o.hypothesis_template = "a {}";
    auto out              = p->run("a", o);
    CHECK(out.size() == 3 && out[0].label == "b" && out[1].label == "a" && near(out[0].score, std::exp(1.0) / (std::exp(1.0) + 2)));
    o.multi_label = true;
    out           = p->run("b", o);
    CHECK(near(out[0].score, 1 / (1 + std::exp(-1.0))) && near(out[1].score, 0.5));
    o.hypothesis_template = "a";
    CHECK_ERROR(p->run("a", o), "no {}");
    o.labels.clear();
    CHECK_ERROR(p->run("a", o), "needs labels");
}

// The logit of a token after others, which has no pattern: only a search of everything can find the best text.
float logit(const std::vector<int64_t> & ids, int64_t next) {
    uint32_t h = 14;
    for (const int64_t id : ids) h = (h ^ static_cast<uint32_t>(id)) * 16777619u + 13;
    h = (h ^ static_cast<uint32_t>(next)) * 2654435761u;
    return static_cast<float>(h >> 20) / 1024.0f;
}

void test_text2text(const fs::path & dir) {
    const int64_t size = 7;
    make_model(dir, { { "model_type", "bart" }, { "is_encoder_decoder", true }, { "decoder_start_token_id", 1 }, { "eos_token_id", 2 }, { "prefix", "a " }, { "max_position_embeddings", 32 },
                      { "task_specific_params", { { "summarization", { { "prefix", "b " }, { "max_length", 3 } } }, { "translation_x_to_y", { { "prefix", "c " } } } } } });
    write(dir / "onnx" / "encoder_model.onnx", "");
    write(dir / "onnx" / "decoder_model_merged.onnx", "");
    backend->graphs["encoder_model"] = { kInputs, { info("last_hidden_state", DType::f32, { -1, -1, 1 }) }, [](const ValueMap & in) {
        const Tensor ids = in.at("input_ids")->to_cpu();
        Tensor       out(DType::f32, { 1, ids.shape()[1], 1 });
        for (size_t i = 0; i < ids.count(); ++i) out.as<float>()[i] = static_cast<float>(ids.as<int64_t>()[i]);
        return ValueMap{ { "last_hidden_state", make_value(out) } };
    } };
    // The cache has the ids, and each step is made of all of them.
    std::vector<int64_t> heard;
    size_t               most = 0;
    backend->graphs["decoder_model_merged"] = {
        { info("input_ids", DType::i64, { -1, -1 }), info("encoder_hidden_states", DType::f32, { -1, -1, 1 }), info("encoder_attention_mask", DType::i64, { -1, -1 }), info("past_key_values.0.decoder.key", DType::f32, { -1, 1, -1, 1 }), info("past_key_values.0.encoder.key", DType::f32, { -1, 1, -1, 1 }) },
        { info("logits", DType::f32, { -1, -1, size }), info("present.0.decoder.key", DType::f32, { -1, 1, -1, 1 }), info("present.0.encoder.key", DType::f32, { -1, 1, -1, 1 }) },
        [&](const ValueMap & in) {
            const Tensor  ids = in.at("input_ids")->to_cpu(), past = in.at("past_key_values.0.decoder.key")->to_cpu(), states = in.at("encoder_hidden_states")->to_cpu(), cross = in.at("past_key_values.0.encoder.key")->to_cpu();
            const int64_t batch = ids.shape()[0], before = past.shape()[2];
            CHECK(ids.shape()[1] == 1 && states.shape()[0] == batch && in.at("encoder_attention_mask")->shape()[0] == batch && cross.shape()[0] == batch && cross.shape()[2] == (before ? 1 : 0));
            heard.resize(static_cast<size_t>(states.shape()[1]));
            std::transform(states.as<float>(), states.as<float>() + heard.size(), heard.begin(), [](float x) { return static_cast<int64_t>(x); });
            most = std::max(most, static_cast<size_t>(batch));
            Tensor out(DType::f32, { batch, 1, size }), present(DType::f32, { batch, 1, before + 1, 1 }), constant(DType::f32, { batch, 1, 1, 1 });
            for (int64_t b = 0; b < batch; ++b) {
                std::vector<int64_t> all(static_cast<size_t>(before));
                std::transform(past.as<float>() + b * before, past.as<float>() + (b + 1) * before, all.begin(), [](float x) { return static_cast<int64_t>(x); });
                all.push_back(ids.as<int64_t>()[b]);
                std::transform(all.begin(), all.end(), present.as<float>() + b * (before + 1), [](int64_t x) { return static_cast<float>(x); });
                for (int64_t k = 0; k < size; ++k) out.as<float>()[b * size + k] = logit(all, k);
            }
            return ValueMap{ { "logits", make_value(out) }, { "present.0.decoder.key", make_value(present) }, { "present.0.encoder.key", make_value(constant) } };
        }
    };
    const auto                   p = pipeline<Text2TextGeneration>(dir, backend);
    Text2TextGeneration::Options o;
    o.max_new_tokens  = 4;
    std::string shown;
    o.on_text         = [&](size_t, const std::string & text) { return shown += text, true; };
    const auto greedy = p->run("d", o);
    CHECK((heard == std::vector<int64_t>{ 1, 4, 7, 2 }) && shown == greedy.text && most == 1); // the prefix is "a "

    // The best of all texts of up to 4 tokens
    std::vector<int64_t> best;
    double               high = -1e9;
    const auto           walk = [&](const auto & self, std::vector<int64_t> ids, double score) -> void {
        double sum = 0;
        for (int64_t k = 0; k < size; ++k) sum += std::exp(logit(ids, k));
        for (int64_t k = 0; k < size; ++k) {
            const double s = score + logit(ids, k) - std::log(sum);
            auto         more = ids;
            if (k != 2) more.push_back(k);
            const size_t length = ids.size(); // of the new ones, with the token that ends it
            if (k == 2 || length == 4) {
                if (s / static_cast<double>(length) > high) high = s / static_cast<double>(length), best.assign(more.begin() + 1, more.end());
            } else {
                self(self, more, s);
            }
        }
    };
    walk(walk, { 1 }, 0);
    o.num_beams      = 400; // more than there are texts of 3 tokens
    o.early_stopping = GenerationOptions::EarlyStopping::never;
    shown.clear();
    const auto beams = p->run("d", o);
    CHECK(beams.ids == best && beams.ids != greedy.ids && shown == beams.text && most > 100);
    o.do_sample = true;
    CHECK_ERROR(p->run("d", o), "do_sample");

    // The parameters of a task, and languages
    const auto s = pipeline<Summarization>(dir, backend)->run("d");
    CHECK((heard == std::vector<int64_t>{ 1, 5, 7, 2 }) && s.ids.size() <= 2);
    const auto           t = pipeline<Translation>(dir, backend);
    Translation::Options languages;
    languages.max_new_tokens  = 1;
    languages.source_language = "x";
    languages.target_language = "y";
    t->run("d", languages);
    CHECK((heard == std::vector<int64_t>{ 1, 6, 7, 2 }));
    languages.target_language = "z";
    CHECK_ERROR(t->run("d", languages), "does not know the language 'x'");
}

} // namespace

int main() {
    TempDir tmp;
    test_token_classification(tmp.path / "ner");
    test_question_answering(tmp.path / "qa");
    test_fill_mask(tmp.path / "mask");
    test_zero_shot(tmp.path / "zero");
    test_text2text(tmp.path / "text2text");
    std::puts("ok");
}
