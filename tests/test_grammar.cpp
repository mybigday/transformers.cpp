// Structured output: random text under each format must follow it, and what follows it must be possible.
// `test_grammar <repo dir>` does the same with the tokenizer of a model, and measures.
#include "check.h"
#include "nlohmann/json.hpp"
#include "transformers/error.h"
#include "transformers/grammar.h"
#include "transformers/source.h"
#include "transformers/tokenizer.h"

#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <regex>

using namespace transformers;
using nlohmann::json;

namespace {

// One token for each byte, as in GPT-2, and some longer ones, of which some end inside of a character.
std::shared_ptr<const Tokenizer> byte_tokenizer() {
    const auto utf8 = [](int c) { return c < 128 ? std::string(1, static_cast<char>(c)) : std::string{ static_cast<char>(0xC0 | c >> 6), static_cast<char>(0x80 | (c & 63)) }; };
    std::string characters[256];
    int         next = 256;
    for (int b = 0; b < 256; ++b) characters[b] = utf8((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : next++);
    json vocab = { { "<eos>", 0 } };
    int  id    = 1;
    for (const auto & c : characters) vocab[c] = id++;
    for (const char * text : { "true", "false", "\": ", "\", \"", "{\"", "\"}", "name", "age", " \xe4\xbd", "\xa0\xe5\xa5\xbd", "12", "  ", "yes", " because" }) {
        std::string token;
        for (const char * c = text; *c; ++c) token += characters[static_cast<uint8_t>(*c)];
        vocab[token] = id++;
    }
    return Tokenizer::from_json(json{ { "model", { { "type", "BPE" }, { "vocab", vocab }, { "merges", json::array() } } },
                                      { "decoder", { { "type", "ByteLevel" } } },
                                      { "pre_tokenizer", { { "type", "ByteLevel" }, { "add_prefix_space", false }, { "use_regex", false } } },
                                      { "added_tokens", { { { "id", 0 }, { "content", "<eos>" }, { "special", true }, { "single_word", false }, { "lstrip", false }, { "rstrip", false }, { "normalized", false } } } } }
                                    .dump());
}

struct Setup {
    std::shared_ptr<const Tokenizer> tokenizer;
    std::vector<int64_t>             eos;
    size_t                           logits; // more than there are tokens, as in many models
};

std::shared_ptr<LogitsProcessor> start(const Setup & s, const LogitsProcessorFactory & format) { return format({ { 5, 6 }, s.eos, s.tokenizer }); }

// Whether the format lets a model write these tokens and then end.
bool allows(const Setup & s, const LogitsProcessorFactory & format, const std::vector<int64_t> & text) {
    const auto           processor = start(s, format);
    std::vector<int64_t> ids{ 5, 6 };
    for (size_t i = 0; i <= text.size(); ++i) {
        const int64_t      next = i < text.size() ? text[i] : s.eos[0];
        std::vector<float> logits(s.logits, 1);
        processor->process(ids, logits.data(), logits.size());
        for (size_t k = s.logits - 10; k < s.logits; ++k) CHECK(std::isinf(logits[k]));
        if (std::isinf(logits[static_cast<size_t>(next)])) return false;
        ids.push_back(next);
    }
    return true;
}
bool allows(const Setup & s, const LogitsProcessorFactory & format, const std::string & text) {
    EncodeOptions options;
    options.add_special_tokens = false;
    return allows(s, format, s.tokenizer->encode(text, std::nullopt, options).ids);
}

// Random text of the format, or nothing when it does not end soon.
std::optional<std::string> random_text(const Setup & s, const LogitsProcessorFactory & format, std::mt19937 & random) {
    const auto           processor = start(s, format);
    std::vector<int64_t> ids{ 5, 6 };
    for (int step = 0; step < 400; ++step) {
        std::vector<float> logits(s.logits, 0);
        processor->process(ids, logits.data(), logits.size());
        std::vector<int64_t> possible;
        for (size_t i = 0; i < logits.size(); ++i) {
            if (!std::isinf(logits[i])) possible.push_back(static_cast<int64_t>(i));
        }
        CHECK(!possible.empty());
        // Ends as soon as it can, half of the time.
        int64_t id = possible[random() % possible.size()];
        if (!std::isinf(logits[static_cast<size_t>(s.eos[0])]) && random() % 2) id = s.eos[0];
        // Quotes and brackets are rare among so many tokens.
        if (random() % 3) {
            for (int tries = 0; tries < 200; ++tries) {
                const int64_t     other = possible[random() % possible.size()];
                const std::string b     = s.tokenizer->token_bytes(other);
                if (b == "\"" || b == "}" || b == "]" || b == "," || b == ">") {
                    id = other;
                    break;
                }
            }
        }
        if (id == s.eos[0]) return s.tokenizer->decode({ ids.begin() + 2, ids.end() });
        ids.push_back(id);
    }
    return std::nullopt;
}

void test_formats(const Setup & s, int runs) {
    const std::string schema = R"({"type": "object", "properties": {
        "name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "tags": {"type": "array", "items": {"enum": ["a", "bcd"]}, "maxItems": 3}, "ok": {"type": "boolean"}}, "required": ["name", "age", "ok"]})";
    const auto valid = [](const std::string & text) {
        const json j = json::parse(text, nullptr, false);
        if (!j.is_object() || !j.contains("name") || !j.contains("age") || !j.contains("ok")) return false;
        for (const auto & [key, value] : j.items()) {
            if (key == "name" ? !value.is_string() : key == "ok" ? !value.is_boolean() : key != "age" && key != "tags") return false;
        }
        if (j.contains("tags")) {
            if (!j["tags"].is_array() || j["tags"].size() > 3) return false;
            for (const auto & t : j["tags"]) {
                if (t != "a" && t != "bcd") return false;
            }
        }
        return j["age"].is_number_integer() && j["age"] >= 0 && j["age"] <= 150;
    };
    const auto matches = [](const char * pattern) { return [r = std::regex(pattern)](const std::string & text) { return std::regex_match(text, r); }; };

    JsonOptions compact;
    compact.max_whitespace = 0;
    struct {
        const char *                             name;
        LogitsProcessorFactory                   format;
        std::function<bool(const std::string &)> valid;
    } const cases[] = {
        { "json_schema", json_schema(schema), valid },
        { "json_schema, compact", json_schema(schema, compact), [&](const std::string & t) { return valid(t) && t.find('\n') == std::string::npos; } },
        { "json_object", json_object(), [](const std::string & t) { return json::parse(t, nullptr, false).is_object(); } },
        { "regex", regex("(\\d{3}-){2}[a-f]+"), matches("(\\d{3}-){2}[a-f]+") },
        { "grammar", grammar("root ::= answer (\" because \" [a-z ]+)?\nanswer ::= \"yes\" | \"no\""), matches("(yes|no)( because [a-z ]+)?") },
        { "lark", lark_grammar("start: \"<\" WORD \">\"\nWORD: /[a-z]+/"), matches("<[a-z]+>") },
    };
    std::mt19937 random(3);
    for (const auto & c : cases) {
        int done = 0;
        for (int i = 0; i < runs; ++i) {
            const auto text = random_text(s, c.format, random);
            if (!text) continue;
            ++done;
            if (c.valid(*text)) continue;
            std::fprintf(stderr, "%s: %s\n", c.name, text->c_str());
            CHECK(false);
        }
        std::printf("%-22s %d of %d random texts ended, and all of them are valid\n", c.name, done, runs);
        CHECK(done > 0);
    }

    CHECK(allows(s, cases[0].format, R"({"name": "\u4f60 你好 é", "age": 42, "ok": true})"));
    CHECK(allows(s, cases[0].format, "{\n  \"name\": \"\",\n  \"age\": 0,\n  \"tags\": [\"a\", \"bcd\"],\n  \"ok\": false\n}"));
    CHECK(!allows(s, cases[0].format, R"({"name": "x", "age": 151, "ok": true})"));
    CHECK(!allows(s, cases[0].format, R"({"name": "x", "ok": true})"));
    CHECK(!allows(s, cases[0].format, R"({"name": "x", "age": 1, "ok": true, "more": 1})"));
    CHECK(!allows(s, cases[0].format, "{\"name\": " + std::string(33, ' ') + "\"x\", \"age\": 1, \"ok\": true}"));
    CHECK(allows(s, cases[1].format, R"({"name": "x", "age": 1, "ok": true})"));
    CHECK(!allows(s, cases[1].format, R"({"name":"x", "age": 1, "ok": true})"));
    JsonOptions loose;
    loose.additional = loose.any_order = true;
    CHECK(allows(s, json_schema(schema, loose), R"({"ok": true, "age": 1, "name": "x"})"));
    CHECK(allows(s, json_schema(schema, loose), R"({"name": "x", "age": 1, "ok": true, "more": [1, {}]})"));
    CHECK(allows(s, cases[2].format, R"({"a": [1, 2.5e3, null, {"b": "c"}]})"));
    CHECK(!allows(s, cases[2].format, R"([1])"));
    CHECK(allows(s, cases[4].format, "yes because it is"));
    CHECK(!allows(s, cases[4].format, "yes becaus"));

    const auto call = structural_tag(R"({"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<call="],
        "tags": [{"begin": "<call=f>", "content": {"type": "json_schema", "json_schema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}, "end": "</call>"}]}})");
    CHECK(allows(s, call, "Free text 你好."));
    CHECK(allows(s, call, "I call <call=f>{\"x\": 3}</call> now"));
    CHECK(!allows(s, call, "I call <call=f>{\"x\": \"3\"}</call> now"));
}

void test_errors(const Setup & s) {
    CHECK_ERROR(json_schema("{"), "not valid JSON");
    CHECK_ERROR(json_schema(R"({"properties": {"a": {"type": "array", "uniqueItems": true}}})"), "uniqueItems");
    json_schema(R"({"properties": {"not": {"type": "array", "uniqueItems": false}}})"); // only the name of a property
    CHECK_ERROR(start(s, json_schema(R"({"type": "strin"})")), "the grammar cannot be used");
    const std::string of_format = R"({"type": "string", "format": "no-such-format"})";
    CHECK_ERROR(json_schema(of_format), "no-such-format");
    const std::string warned = R"({"type": "number", "multipleOf": 0.5})";
    for (int i = 0; i < 2; ++i) CHECK_ERROR(start(s, json_schema(warned)), "multipleOf"); // the second time too
    JsonOptions ignore;
    ignore.ignore_unsupported = true;
    CHECK(start(s, json_schema(of_format, ignore)) != nullptr && start(s, json_schema(warned, ignore)) != nullptr);
    CHECK_ERROR(start(s, json_schema(warned)), "multipleOf");
    CHECK_ERROR(start(s, regex("(")), "the grammar cannot be used");
    CHECK_ERROR(start(s, grammar("root ::= other")), "the grammar cannot be used");
    CHECK_ERROR(start(s, structural_tag("{}")), "the grammar cannot be used");
    CHECK_ERROR(regex("a")({ {}, s.eos, nullptr }), "tokenizer");
    CHECK_ERROR(regex("a")({ {}, {}, s.tokenizer }), "eos_token_id");

    const auto         processor = start(s, regex("a"));
    std::vector<float> logits(s.logits);
    CHECK_ERROR(processor->process({ 5, 6, s.tokenizer->encode("b").ids[0] }, logits.data(), logits.size()), "does not fit the grammar");
}

// token_bytes() of the parts of a text is the text.
void test_token_bytes(const Tokenizer & t) {
    for (const std::string text : { "Hello, world! It's 12:30.", "a  b\n\n\tc", "你好,世界 🙂 é", "{\"key\": [1, 2]}" }) {
        EncodeOptions options;
        options.add_special_tokens = false;
        std::string  bytes;
        const auto   ids = t.encode("x" + text, std::nullopt, options).ids;
        for (const int64_t id : ids) bytes += t.token_bytes(id);
        if (bytes.compare(0, 1, " ") == 0) bytes.erase(0, 1); // some tokenizers add a space to the text
        if (bytes == "x" + text) continue;
        std::fprintf(stderr, "'%s' instead of '%s'\n", bytes.c_str(), text.c_str());
        CHECK(false);
    }
}

void measure(const Setup & s) {
    using Clock     = std::chrono::steady_clock;
    const auto ms   = [](Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); };
    auto       from = Clock::now();
    start(s, regex("a"));
    std::printf("vocabulary of %zu: %.1f ms\n", s.tokenizer->vocab().size(), ms(from));
    const auto format = json_schema(R"({"type": "object", "properties": {"name": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}, "age": {"type": "integer"}}, "required": ["name", "tags", "age"]})");
    from = Clock::now();
    start(s, format);
    std::printf("schema: %.1f ms\n", ms(from));
    from = Clock::now();
    const auto processor = start(s, format);
    std::printf("again: %.3f ms\n", ms(from));
    std::vector<int64_t> ids{ 5, 6 };
    double               sum = 0, worst = 0;
    const auto           text = s.tokenizer->encode(R"({"name": "Ada Lovelace", "tags": ["mathematics", "computers", "writing"], "age": 36})").ids;
    size_t               steps = 0;
    for (const int64_t id : text) {
        if (s.tokenizer->is_special(id)) continue;
        std::vector<float> logits(s.logits, 1);
        from = Clock::now();
        processor->process(ids, logits.data(), logits.size());
        const double t = ms(from);
        sum += t, worst = std::max(worst, t), ++steps;
        ids.push_back(id);
    }
    std::printf("each token: %.1f us, worst %.1f us\n", sum / static_cast<double>(steps) * 1000, worst * 1000);
}

} // namespace

int main(int argc, char ** argv) {
    Setup s;
    if (argc > 1) {
        const auto source = open_model(std::filesystem::u8path(argv[1]));
        s.tokenizer       = load_tokenizer(*source);
        const json config = json::parse(source->find("config.json")->text());
        const json eos    = config.contains("eos_token_id") ? config["eos_token_id"] : json(1);
        s.eos             = eos.is_array() ? eos.get<std::vector<int64_t>>() : std::vector<int64_t>{ eos.get<int64_t>() };
        s.logits          = s.tokenizer->vocab().size() + 64;
        test_token_bytes(*s.tokenizer);
        measure(s);
        test_formats(s, 20);
        return 0;
    }
    s.tokenizer = byte_tokenizer();
    s.eos       = { 0 };
    s.logits    = s.tokenizer->vocab().size() + 40;
    test_token_bytes(*s.tokenizer);
    test_formats(s, 200);
    test_errors(s);
    std::printf("ok\n");
}
