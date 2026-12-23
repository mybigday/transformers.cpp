// Compares the parser of answers with that of Hugging Face `transformers`; see fixtures/response/golden.py.
#include "check.h"
#include "tokenizer/response/content_parsers.h"
#include "transformers/response_parser.h"

#include <chrono>
#include <fstream>
#include <functional>

using namespace transformers;
using Json = nlohmann::ordered_json; // the order of the fields matters

namespace {

int failures = 0;

void differ(const std::string & what, const std::string & got, const std::string & want) {
    if (++failures <= 10) std::fprintf(stderr, "%s\n  got:  %s\n  want: %s\n", what.c_str(), got.c_str(), want.c_str());
}

// As JSON; "error" when it throws
std::string result_of(const std::function<Json()> & f) {
    try {
        return f().dump();
    } catch (const Error &) {
        return "error";
    }
}

Json to_json(const std::vector<ResponseEvent> & events) {
    Json out = Json::array();
    for (const auto & e : events) {
        if (e.type == ResponseEvent::Type::open) {
            out.push_back({ { "type", "region_open" }, { "field", e.field } });
        } else if (e.type == ResponseEvent::Type::chunk) {
            out.push_back({ { "type", "region_chunk" }, { "field", e.field }, { "text", e.text }, { "dirty", e.dirty } });
        } else {
            out.push_back({ { "type", "region_close" }, { "field", e.field }, { "value", Json::parse(e.value) } });
        }
    }
    return out;
}

void compare(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    CHECK(file.good());
    const Json golden = Json::parse(file);
    for (const auto & t : golden.at("bad_templates")) {
        if (result_of([&] { return ResponseTemplate::from_json(t.dump()), Json(); }) != "error") differ("a wrong template is taken", t.dump(), "error");
    }
    for (const auto & c : golden.at("contents")) {
        const auto got = result_of([&] { return tokenizer::make_content_parser(c.at("name").get<std::string>(), c.at("args"))(c.at("text").get<std::string>()); });
        if (const auto want = c.contains("error") ? "error" : c.at("value").dump(); got != want) differ(c.at("name").dump() + " " + c.at("text").dump(), got, want);
    }
    std::vector<std::shared_ptr<const Tokenizer>> tokenizers;
    for (const auto & t : golden.at("tokenizers")) tokenizers.push_back(Tokenizer::from_json(t.at("tokenizer").dump(), t.at("config").dump()));
    for (const auto & a : golden.at("answers")) {
        const bool  with_ids = a.contains("tokenizer");
        const auto  response = ResponseTemplate::from_json(golden.at("templates").at(a.at("template").get<size_t>()).dump(), with_ids ? tokenizers.at(a.at("tokenizer").get<size_t>()) : nullptr);
        const auto  tools    = a.at("tools").is_null() ? "" : a.at("tools").dump();
        const Json & prompt  = a.at("prompt");
        ResponseParser parser = prompt.is_string() ? ResponseParser(response, prompt.get<std::string>(), tools) : ResponseParser(response, prompt.get<std::vector<int64_t>>(), tools);
        const auto     where  = a.dump().substr(0, 600);
        if (to_json(parser.initial_events()).dump() != a.at("initial").dump()) differ(where, to_json(parser.initial_events()).dump(), a.at("initial").dump());
        for (const auto & step : a.at("steps")) {
            const Json & part = step.at("part");
            const auto   got  = result_of([&] { return to_json(part.is_null() ? parser.finish() : part.is_string() ? parser.feed(part.get<std::string>()) : parser.feed(part.get<std::vector<int64_t>>())); });
            const auto   want = step.contains("error") ? "error" : step.at("events").dump();
            if (got != want) {
                differ(where + "\n  at " + part.dump(), got, want);
                break;
            }
        }
        if (a.contains("message") && parser.message() != a.at("message").dump()) differ(where, parser.message(), a.at("message").dump());
    }
    std::printf("%zu answers, %zu contents: %d differ\n", golden.at("answers").size(), golden.at("contents").size(), failures);
    CHECK(failures == 0);
}

void test_text() {
    const auto t = ResponseTemplate::from_json(R"({"defaults":{"role":"assistant"},"start_anchor":"A:","fields":{
        "calls":{"open":"<t>","close":"</t>","content":"json","repeats":true},"content":{"content_args":{"strip":false}}}})");
    // Characters that are cut, and a prompt with earlier answers
    ResponseParser parser(t, "A:one A:two ");
    CHECK(parser.initial_events().size() == 2 && parser.message() == R"({"role":"assistant"})");
    const std::string text = "\xe6\xbc\xa2<\xf0\x9f\x99\x82<t>[1]</t>";
    std::string       shown;
    ResponseParser    moved = std::move(parser);
    for (const char c : text) {
        for (const auto & e : moved.feed(std::string(1, c))) shown += e.text + "|";
    }
    moved.finish();
    CHECK(shown == "\xe6\xbc\xa2|<\xf0\x9f\x99\x82|||[|1|]||" && moved.message() == "{\"role\":\"assistant\",\"content\":\"two \xe6\xbc\xa2<\xf0\x9f\x99\x82\",\"calls\":[[1]]}");
    CHECK_ERROR(moved.feed("x"), "over already");
    CHECK_ERROR(moved.feed(std::vector<int64_t>{ 1 }), "no tokenizer");

    // What was complete before an error stays.
    ResponseParser broken(t, "A:");
    broken.feed("text<t>{\"a\": 1}</t>");
    CHECK_ERROR(broken.feed("<t>{</t>"), "not JSON");
    CHECK(broken.message() == R"({"role":"assistant","content":"text","calls":[{"a":1}]})");
    CHECK_ERROR(broken.finish(), "could not be read");
    CHECK_ERROR(parse_response(t, "<t>" + std::string(100000, '['), "A:"), "nested too deeply");

    ResponseParser stopped(t, "A:", "", { "STOP", "<t>" });
    stopped.feed("oneST");
    CHECK(stopped.message() == R"({"role":"assistant"})");
    stopped.feed("ART<t>[1]</t>");
    stopped.finish();
    CHECK(stopped.message() == R"({"role":"assistant","content":"oneSTART"})");
    CHECK_ERROR(ResponseParser(t, "", "{}"), "tools must be a JSON array");
}

} // namespace

int main(int argc, char ** argv) {
    test_text();
    compare(argc > 1 ? argv[1] : FIXTURES "/response/golden.json");
}
