// Compares with the results of Hugging Face `tokenizers` (see fixtures/tokenizers/golden.py).
#include "check.h"
#include "nlohmann/json.hpp"
#include "transformers/source.h"
#include "transformers/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <set>

using namespace transformers;
using json = nlohmann::json;
using Ids  = std::vector<int64_t>;

namespace {

// Python reports characters, and this library bytes.
std::vector<int64_t> characters(const std::vector<Offsets> & offsets, const std::vector<int32_t> & sequences, const std::string & text, const std::string & pair) {
    std::vector<int64_t> out;
    const auto           count = [](const std::string & s, size_t end) {
        CHECK(end <= s.size());
        return std::count_if(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(end), [](char c) { return (static_cast<unsigned char>(c) & 0xc0) != 0x80; });
    };
    for (size_t i = 0; i < offsets.size(); ++i) {
        const std::string & s = sequences[i] == 1 ? pair : text;
        out.push_back(count(s, offsets[i].start));
        out.push_back(count(s, offsets[i].end));
    }
    return out;
}

std::vector<std::string> split_words(const std::string & s) {
    std::vector<std::string> out;
    for (size_t at = 0;;) {
        const size_t end = s.find(' ', at);
        out.push_back(s.substr(at, end - at));
        if (end == std::string::npos) return out;
        at = end + 1;
    }
}

int compare(const std::string & golden) {
    using Strategy = Truncation::Strategy;
    const Truncation cuts[] = { { 12, 0, Strategy::longest_first, Side::right }, { 9, 2, Strategy::longest_first, Side::right }, { 9, 1, Strategy::longest_first, Side::left },
                                { 10, 1, Strategy::only_first, Side::right }, { 11, 0, Strategy::only_second, Side::left } };
    int failures = 0;
    for (const auto & set : json::parse(open_file(std::filesystem::u8path(golden))->text())) {
        const auto text      = set.contains("path") ? open_file(std::filesystem::u8path(set["path"].get<std::string>()))->text() : set["tokenizer"].dump();
        const auto start     = std::chrono::steady_clock::now();
        const auto tokenizer = Tokenizer::from_json(text);
        const auto ms        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        int        bad       = 0;
        for (const auto & c : set["cases"]) {
            const auto input = c["text"].get<std::string>();
            const auto pair  = c["pair"].is_null() ? std::optional<std::string>() : c["pair"].get<std::string>();
            const auto check = [&](const char * what, const json & got, const json & expected) {
                if (got == expected) return;
                if (++bad <= 3) std::fprintf(stderr, "%s: %s of %s\n  expected %s\n  got      %s\n", set["name"].get<std::string>().c_str(), what, c["text"].dump().c_str(), expected.dump().substr(0, 400).c_str(), got.dump().substr(0, 400).c_str());
            };
            check("ids", tokenizer->encode(input, pair).ids, c["ids"]);

            EncodeOptions options;
            options.offsets = true;
            const auto e    = tokenizer->encode(input, pair, options);
            check("ids with offsets", e.ids, c["ids"]);
            check("type_ids", e.type_ids, c["type_ids"]);
            check("tokens", e.tokens, c["tokens"]);
            check("offsets", characters(e.offsets, e.sequence_ids, input, pair.value_or("")), c["offsets"]);
            check("word_ids", e.word_ids, c["words"]);
            check("sequence_ids", e.sequence_ids, c["sequences"]);
            check("special_tokens_mask", e.special_tokens_mask, c["special"]);

            options.overflowing = true;
            for (size_t i = 0; i < c["cuts"].size(); ++i) {
                options.truncation = cuts[i];
                json got;
                try {
                    auto       first = tokenizer->encode(input, pair, options);
                    const auto rest  = first.overflowing;
                    const auto add   = [&](const Encoding & p) { got.push_back({ p.ids, characters(p.offsets, p.sequence_ids, input, pair.value_or("")) }); };
                    add(first);
                    for (const auto & p : rest) add(p);
                } catch (const Error &) {
                }
                check(("truncation " + std::to_string(i)).c_str(), got, c["cuts"][i]);
            }

            EncodeOptions plain;
            plain.add_special_tokens = false;
            check("plain ids", tokenizer->encode(input, pair, plain).ids, c["plain"]);
            check("plain type_ids", tokenizer->encode(input, pair, plain).type_ids, c["plain_types"]);

            EncodeOptions words;
            words.offsets    = true;
            const auto first = split_words(input), second = split_words(pair.value_or(""));
            const auto split = tokenizer->encode_words(first, pair ? std::optional<std::vector<std::string>>(second) : std::nullopt, words);
            json       offsets = json::array();
            for (size_t i = 0; i < split.size(); ++i) {
                const auto & list = split.sequence_ids[i] == 1 ? second : first;
                for (const auto n : characters({ split.offsets[i] }, { 0 }, split.word_ids[i] < 0 ? "" : list[static_cast<size_t>(split.word_ids[i])], "")) offsets.push_back(n);
            }
            check("offsets in words", offsets, c["split"]["offsets"]);
            check("ids of words", split.ids, c["split"]["ids"]);
            check("word_ids of words", split.word_ids, c["split"]["words"]);

            EncodeOptions literal;
            literal.special_tokens_as_text = true;
            check("ids without special tokens", tokenizer->encode(input, pair, literal).ids, c["no_special"]);

            const auto ids = c["ids"].get<Ids>();
            check("text", tokenizer->decode(ids), c["decoded"]);
            DecodeOptions all;
            all.skip_special_tokens = false;
            check("full text", tokenizer->decode(ids, all), c["decoded_all"]);
            if (!c["stream"].is_null()) {
                DecodeStream             stream(*tokenizer, false);
                std::vector<std::string> parts;
                for (const auto id : ids) parts.push_back(stream.step(id));
                check("stream", parts, c["stream"]);
            }
        }
        for (const auto & c : set["loose"]) {
            const auto got = tokenizer->decode(c[0].get<Ids>(), { false, false });
            if (got != c[1] && ++bad <= 3) std::fprintf(stderr, "%s: text of %s\n  expected %s\n  got      %s\n", set["name"].get<std::string>().c_str(), c[0].dump().c_str(), c[1].dump().c_str(), json(got).dump(-1, ' ', false, json::error_handler_t::replace).c_str());
        }
        std::printf("%-4s %3d wrong in %zu texts  load %.0f ms  %s\n", bad ? "FAIL" : "ok", bad, set["cases"].size(), ms, set["name"].get<std::string>().c_str());
        failures += bad;
    }
    return failures;
}

// See fixtures/tokenizers/chat.py.
int compare_chat(const std::string & golden) {
    const std::string tokenizer = R"({"model":{"type":"WordLevel","vocab":{}}})";
    int               failures  = 0;
    for (const auto & set : nlohmann::ordered_json::parse(open_file(std::filesystem::u8path(golden))->text())) {
        const auto t   = Tokenizer::from_json(tokenizer, set["special"].dump(), { { "default", set["template"].get<std::string>() } });
        int        bad = 0, index = 0;
        for (const auto & c : set["cases"]) {
            const auto part = [&](const char * key) { return c.contains(key) ? c[key].dump() : std::string(); };
            ChatOptions options;
            options.add_generation_prompt  = c.value("add_generation_prompt", false);
            options.continue_final_message = c.value("continue_final_message", false);
            options.tools                  = part("tools");
            options.documents              = part("documents");
            options.variables              = part("variables");
            nlohmann::ordered_json got;
            std::string            error;
            try {
                got = t->apply_chat_template(part("messages"), options);
            } catch (const Error & e) {
                error = e.what();
            }
            if (got != c["text"] && ++bad <= 3) std::fprintf(stderr, "%s, chat %d:\n  expected %s\n  got      %s %s\n", set["name"].get<std::string>().c_str(), index, c["text"].dump().c_str(), got.dump().c_str(), error.c_str());
            ++index;
        }
        std::printf("%-4s %3d wrong in %zu chats  %s\n", bad ? "FAIL" : "ok", bad, set["cases"].size(), set["name"].get<std::string>().c_str());
        failures += bad;
    }
    return failures;
}

void test_batch() {
    const auto golden    = json::parse(open_file(FIXTURES "/tokenizers/golden.json")->text());
    const auto file      = golden[0]["tokenizer"].dump();
    const auto right     = Tokenizer::from_json(file, R"({"pad_token":"[PAD]","model_max_length":512})");
    const auto left      = Tokenizer::from_json(file, R"({"pad_token":{"content":"[PAD]"},"padding_side":"left","model_max_length":1e30})");
    CHECK(right->max_length() == 512 && left->max_length() == 0);
    const std::vector<Encoding> two = { right->encode("Hello"), right->encode("Hello, world!") };
    const size_t                n = two[1].ids.size(), pad = n - two[0].ids.size();
    CHECK(pad > 0);
    const auto a = make_batch(*right, two), b = make_batch(*left, two);
    const auto ids  = a.at("input_ids")->to_cpu();
    const auto mask = a.at("attention_mask")->to_cpu();
    CHECK((ids.shape() == Shape{ 2, static_cast<int64_t>(n) }));
    CHECK(ids.as<int64_t>()[n - 1] == *right->pad_token_id() && mask.as<int64_t>()[n - 1] == 0 && mask.as<int64_t>()[0] == 1);
    const auto left_mask = b.at("attention_mask")->to_cpu();
    CHECK(left_mask.as<int64_t>()[0] == 0 && left_mask.as<int64_t>()[n - 1] == 1);
    CHECK_ERROR(make_batch(*Tokenizer::from_json(file), two), "padding token");

    EncodeOptions options;
    options.truncation.max_length = 5;
    const auto cut     = right->encode("one two three four five", "six seven eight", options);
    CHECK(cut.ids.size() == 5 && cut.ids.front() == *right->token_to_id("[CLS]") && cut.ids.back() == *right->token_to_id("[SEP]"));
    CHECK(right->encode("\xff\xc3(", std::nullopt).ids.size() >= 2); // invalid UTF-8

    CHECK_ERROR(Tokenizer::from_json("{"), "invalid tokenizer");
    CHECK_ERROR(Tokenizer::from_json(R"({"model":{"type":"New","vocab":{}}})"), "not supported: New");
    CHECK_ERROR(Tokenizer::from_json(R"({"normalizer":{"type":"New"},"model":{"type":"WordLevel","vocab":{}}})"), "not supported: New");
}

// What golden.json has no cases for.
void test_features() {
    json       file   = json::parse(open_file(FIXTURES "/tokenizers/golden.json")->text())[0]["tokenizer"];
    const auto config = R"({"pad_token":"[PAD]","cls_token":{"content":"[CLS]"},"clean_up_tokenization_spaces":true,"chat_template":[
        {"name":"default","template":"{{ messages[0].content }}{{ cls_token }}"},{"name":"tool_use","template":"{{ tools | length }}"}]})";
    file["truncation"] = { { "max_length", 7 }, { "stride", 2 }, { "strategy", "OnlyFirst" }, { "direction", "Left" } };
    file["padding"]    = { { "strategy", { { "Fixed", 9 } } }, { "direction", "Left" }, { "pad_to_multiple_of", 4 }, { "pad_id", 0 }, { "pad_type_id", 1 }, { "pad_token", "[PAD]" } };
    const auto t       = Tokenizer::from_json(file.dump(), config);

    // What the file says is known, but not applied.
    CHECK(t->file_truncation() && t->file_truncation()->max_length == 7 && t->file_truncation()->stride == 2);
    CHECK(t->file_truncation()->strategy == Truncation::Strategy::only_first && t->file_truncation()->side == Side::left);
    CHECK(t->file_padding() && t->file_padding()->length == 9 && t->file_padding()->multiple_of == 4 && t->file_padding()->side == Side::left && t->file_padding()->type_id == 1);
    const std::string text = "Hello, world! How are you today?";
    CHECK(t->encode(text).size() > 7);
    EncodeOptions options;
    options.truncation = *t->file_truncation();
    std::vector<Encoding> list{ t->encode(text, std::nullopt, options) };
    CHECK(list[0].size() == 7);
    pad(*t, list, *t->file_padding());
    CHECK(list[0].size() == 12 && list[0].attention_mask[4] == 0 && list[0].attention_mask[5] == 1 && list[0].type_ids[0] == 1 && list[0].special_tokens_mask[0] == 1);

    Padding padding;
    padding.multiple_of = 8;
    padding.id          = 77;
    list                = { t->encode("Hello"), t->encode(text) };
    pad(*t, list, padding);
    CHECK(list[0].size() == list[1].size() && list[0].size() % 8 == 0 && list[0].ids.back() == 77);

    CHECK(t->special_token("cls_token") == "[CLS]" && !t->special_token("eos_token"));
    CHECK(t->special_token_count() == 2 && t->special_token_count(true) == 3);
    CHECK(t->vocab().at("[CLS]") == *t->token_to_id("[CLS]") && t->is_special(*t->token_to_id("[CLS]")));
    CHECK(t->id_to_token(*t->token_to_id("[SEP]")) == "[SEP]" && t->id_to_token(1 << 30).empty() && t->id_to_token(-1).empty() && !t->token_to_id("no such token"));

    // More tokens
    const auto more = t->with_added_tokens({ { "<new>", true }, { "[CLS]", true } });
    const auto id   = more->token_to_id("<new>");
    CHECK(id && !t->token_to_id("<new>") && more->token_to_id("[CLS]") == t->token_to_id("[CLS]") && more->vocab().size() == t->vocab().size() + 1);
    const auto with_new = more->encode("Hello<new>Hello");
    CHECK(std::count(with_new.ids.begin(), with_new.ids.end(), *id) == 1);
    CHECK(more->decode(with_new.ids).find("<new>") == std::string::npos && more->decode({ *id }, { false, {} }) == "<new>");
    CHECK(more->has_chat_template() && more->special_token("cls_token") == "[CLS]");

    // Units
    options         = {};
    options.offsets = true;
    const auto e    = t->encode("Hello \xe4\xbd\xa0\xe5\xa5\xbd world", "Hello", options);
    CHECK((e.word_to_offsets(1) == Offsets{ 6, 9 }) && (e.word_to_offsets(3) == Offsets{ 13, 18 }) && (e.word_to_offsets(0, 1) == Offsets{ 0, 5 }));
    CHECK(!e.word_to_offsets(9) && !e.word_to_tokens(1, 1) && !e.offset_to_token(5) && !e.offset_to_token(99));
    CHECK(e.offset_to_word(7) == 1 && e.offset_to_word(17) == 3 && e.word_to_tokens(0)->first == 1 && e.offset_to_token(0) == size_t{ 1 });
    CHECK(e.sequence_ids[*e.offset_to_token(0, 1)] == 1);
    const std::string broken = "a\xff\xc3(\xe4\xbd";
    for (const auto & o : t->encode(broken, std::nullopt, options).offsets) CHECK(o.start <= o.end && o.end <= broken.size());
    CHECK(t->encode("").size() == 2 && t->encode_words({}).size() == 2);

    // Chats
    const std::string chat = R"([{"role":"user","content":"Hi"}])";
    ChatOptions       with;
    CHECK(t->apply_chat_template(chat) == "Hi[CLS]");
    {
        // Templates that only take a list of parts get one, and others get the text as it is.
        const std::string messages = R"([{"role":"user","content":"Hi"},{"role":"tool","content":null}])";
        ChatOptions       parts;
        parts.chat_template = "{% for m in messages %}{% for p in m.content or [] %}{% if p['type'] == 'text' %}<{{ p['text'] }}>{% endif %}{% endfor %}{% endfor %}";
        CHECK(t->apply_chat_template(messages, parts) == "<Hi>");
        parts.chat_template = "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content or [] %}{{ p['type'] }}{% endfor %}{% endif %}{% endfor %}";
        CHECK(t->apply_chat_template(messages, parts) == "Hi");
        // Only the roles that need parts get them. The template is that of TranslateGemma, but shorter.
        parts.chat_template = "{% for m in messages %}{% if m.role == 'assistant' %}{% if m.content is not string %}{{ raise_exception('not a string') }}{% endif %}={{ m.content }};"
                              "{% else %}{% if m.content is string %}{{ raise_exception('a string') }}{% endif %}{% set c = m.content[0] %}"
                              "{% if c['type'] == 'text' %}{{ c['source_lang_code'] }}>{{ c['target_lang_code'] }}:{{ c['text'] }}{% endif %}{% endif %}{% endfor %}";
        const std::string ask = R"({"role":"user","content":[{"type":"text","source_lang_code":"en","target_lang_code":"zh-TW","text":"Hi"}]})";
        CHECK(t->apply_chat_template("[" + ask + "]", parts) == "en>zh-TW:Hi");
        CHECK(t->apply_chat_template("[" + ask + R"(,{"role":"assistant","content":"A"},)" + ask + "]", parts) == "en>zh-TW:Hi=A;en>zh-TW:Hi");
        // The assistant gets parts too when a text would be left out.
        parts.chat_template = "{% for m in messages %}{{ m.role }}:{% for p in m.content or [] %}{% if p['type'] == 'text' %}<{{ p['text'] }}>{% endif %}{% endfor %}{% endfor %}";
        CHECK(t->apply_chat_template(R"([{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A"}])", parts) == "system:<S>user:<U>assistant:<A>");
    }
    with.tools = "[{},{}]";
    CHECK(t->apply_chat_template(chat, with) == "2");
    with.chat_template = "default";
    CHECK(t->apply_chat_template(chat, with) == "Hi[CLS]");
    with.chat_template = "{{ messages | length }}";
    CHECK(t->apply_chat_template(chat, with) == "1");
    with.chat_template = "{{ raise_exception('not so') }}";
    CHECK_ERROR(t->apply_chat_template(chat, with), "not so");
    with.chat_template = "{% if %}";
    CHECK_ERROR(t->apply_chat_template(chat, with), "chat template");
    CHECK_ERROR(t->apply_chat_template("{}"), "JSON array");
    CHECK_ERROR(t->apply_chat_template("[{"), "chat template");
    CHECK_ERROR(Tokenizer::from_json(file.dump())->apply_chat_template(chat), "no chat template");

    const auto cleaning = Tokenizer::from_json(json::parse(open_file(FIXTURES "/tokenizers/golden.json")->text())[2]["tokenizer"].dump(), R"({"clean_up_tokenization_spaces":true})");
    const auto spaced   = cleaning->encode("Yes , it 's").ids;
    CHECK(cleaning->decode(spaced).find("Yes, it's") != std::string::npos && cleaning->decode(spaced, { true, false }).find("Yes , it 's") != std::string::npos);

    // A character of several tokens comes out whole, and finish gives an incomplete one.
    const auto bytes = Tokenizer::from_json(json::parse(open_file(FIXTURES "/tokenizers/golden.json")->text())[2]["tokenizer"].dump());
    const auto ids   = bytes->encode("\xe4\xbd\xa0", std::nullopt, { false, {} }).ids;
    CHECK(ids.size() > 1);
    DecodeStream stream(*bytes);
    for (size_t i = 0; i + 1 < ids.size(); ++i) CHECK(stream.step(ids[i]).find_first_not_of(' ') == std::string::npos);
    CHECK(stream.finish() == "\xef\xbf\xbd");
}

// Files that say things in unusual ways
void test_unusual() {
    json file{ { "model", { { "type", "WordLevel" }, { "vocab", { { "a", 0 }, { "b", 1 }, { "a.b", 2 }, { "x", 3 }, { "xaxbx", 4 } } }, { "unk_token", "a" } } } };
    const auto ids = [&](const std::string & text, const std::optional<std::string> & pair = std::nullopt) { return Tokenizer::from_json(file.dump())->encode(text, pair).ids; };
    using Ids      = std::vector<int64_t>;
    // An intersection of classes
    file["normalizer"] = { { "type", "Replace" }, { "pattern", { { "Regex", "[\\p{P}&&[^.]]" } } }, { "content", "" } };
    CHECK(ids("a.b!?") == Ids({ 2 }) && ids("[b&]") == Ids({ 1 }));
    // Characters by number; an escaped backslash before a "u" is not one
    file["normalizer"]["pattern"]["Regex"] = "[^\\u0061-\\u0062]|\\\\u0061";
    CHECK(ids("\u4f60a!") == Ids({ 0 }));
    // A pattern that matches nothing, between all characters
    file["normalizer"] = { { "type", "Replace" }, { "pattern", { { "Regex", "" } } }, { "content", "x" } };
    CHECK(ids("ab") == Ids({ 4 }));
    // Text that is empty before a prefix stays so
    file["normalizer"] = { { "type", "Sequence" }, { "normalizers", { { { "type", "Strip" } }, { { "type", "Prepend" }, { "prepend", "a" } } } } };
    CHECK(ids("\n").empty() && ids("\n.b") == Ids({ 2 }));
    file.erase("normalizer");
    // A template that has its token under another name, and nothing for pairs
    file["post_processor"] = { { "type", "TemplateProcessing" }, { "single", { { { "SpecialToken", { { "id", "x" }, { "type_id", 0 } } } }, { { "Sequence", { { "id", "A" }, { "type_id", 0 } } } } } },
                               { "special_tokens", { { "y", { { "id", "x" }, { "ids", { 3 } }, { "tokens", { "x" } } } } } } };
    CHECK(ids("b") == Ids({ 3, 1 }) && ids("b", "a") == Ids({ 1, 0 }));
    file["post_processor"]["special_tokens"] = json::object();
    CHECK_ERROR(ids("b"), "unknown special token 'x'");
}

// Dropout only changes how a text is split, and differently each time.
void test_dropout() {
    json file = json::parse(open_file(FIXTURES "/tokenizers/golden.json")->text())[2]["tokenizer"];
    file["model"]["dropout"] = 0.5;
    const auto                     t = Tokenizer::from_json(file.dump());
    std::set<std::vector<int64_t>> results;
    const std::string              text = "the quick brown fox jumps over the lazy dog";
    for (int i = 0; i < 20; ++i) {
        const auto e = t->encode(text);
        CHECK(t->decode(e.ids) == t->decode(t->encode(text).ids));
        results.insert(e.ids);
    }
    CHECK(results.size() > 1);
}

} // namespace

int main(int argc, char ** argv) {
    int failures = 0;
    if (argc > 1) {
        const bool chat = std::string(argv[1]) == "--chat";
        for (int i = chat ? 2 : 1; i < argc; ++i) failures += chat ? compare_chat(argv[i]) : compare(argv[i]);
    } else {
        test_batch();
        test_features();
        test_dropout();
        test_unusual();
        failures = compare(FIXTURES "/tokenizers/golden.json") + compare_chat(FIXTURES "/tokenizers/chat.json");
    }
    return failures ? 1 : 0;
}
