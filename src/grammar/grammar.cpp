#include "transformers/grammar.h"

#include "nlohmann/json.hpp"
#include "transformers/error.h"
#include "transformers/tokenizer.h"

#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <limits>
#include <list>
#include <mutex>
#include <set>

namespace transformers {

namespace {

using Json = nlohmann::json;

constexpr int64_t kCacheBytes = 64 << 20; // of compiled grammars, for each tokenizer

// What XGrammar warns about in this thread: parts of a format that it does not enforce.
thread_local std::vector<std::string> * warnings = nullptr;

// Compiles for the vocabulary of one model.
struct Compiler {
    std::weak_ptr<const Tokenizer> tokenizer;
    std::vector<int64_t>           eos;
    size_t                         vocabulary = 0;
    xgrammar::GrammarCompiler      compiler{ xgrammar::NullObj() };
};

std::shared_ptr<Compiler> make_compiler(const GenerationContext & context) {
    std::vector<std::string> tokens;
    for (const auto & [token, id] : context.tokenizer->vocab()) {
        if (id < 0) continue;
        if (static_cast<size_t>(id) >= tokens.size()) tokens.resize(static_cast<size_t>(id) + 1);
        tokens[static_cast<size_t>(id)] = context.tokenizer->token_bytes(id);
    }
    std::vector<int32_t> stop;
    for (const int64_t id : context.eos_token_id) {
        if (id >= 0 && static_cast<size_t>(id) < tokens.size()) stop.push_back(static_cast<int32_t>(id));
    }
    // Without one, the text could not end where the format does.
    if (stop.empty()) throw Error("a grammar needs a token that ends the text: set eos_token_id");
    auto out        = std::make_shared<Compiler>();
    out->tokenizer  = context.tokenizer;
    out->eos        = context.eos_token_id;
    out->vocabulary = tokens.size();
    const xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::RAW, std::nullopt, stop);
    out->compiler = xgrammar::GrammarCompiler(info, 1, true, kCacheBytes); // more threads hardly help
    return out;
}

// One for each tokenizer that is in use. The vocabulary takes tens of milliseconds.
std::shared_ptr<Compiler> compiler_for(const GenerationContext & context) {
    static std::mutex                           mutex;
    static std::list<std::shared_ptr<Compiler>> compilers;

    const std::lock_guard<std::mutex> lock(mutex);
    compilers.remove_if([](const auto & c) { return c->tokenizer.expired(); });
    for (const auto & c : compilers) {
        if (c->tokenizer.lock() == context.tokenizer && c->eos == context.eos_token_id) return c;
    }
    return compilers.emplace_back(make_compiler(context));
}

class GrammarProcessor final : public LogitsProcessor {
public:
    GrammarProcessor(std::shared_ptr<Compiler> compiler, const xgrammar::CompiledGrammar & grammar, size_t prompt)
        : compiler_(std::move(compiler)), matcher_(grammar), seen_(prompt), mask_(static_cast<size_t>(xgrammar::GetBitmaskSize(static_cast<int>(compiler_->vocabulary)))) {}

    void process(const std::vector<int64_t> & ids, float * logits, size_t count) override {
        for (; seen_ < ids.size(); ++seen_) {
            if (!matcher_.AcceptToken(static_cast<int32_t>(ids[seen_]))) {
                throw Error("the token " + std::to_string(ids[seen_]) + " does not fit the grammar; another option, such as forced_bos_token_id, may contradict it");
            }
        }
        auto     size = static_cast<int64_t>(mask_.size());
        DLTensor mask{};
        mask.data   = mask_.data();
        mask.device = { kDLCPU, 0 };
        mask.ndim   = 1;
        mask.dtype  = xgrammar::GetBitmaskDLType();
        mask.shape  = &size;

        constexpr float never = -std::numeric_limits<float>::infinity();
        const size_t    known = std::min(count, compiler_->vocabulary);
        if (matcher_.FillNextTokenBitmask(&mask)) {
            for (size_t begin = 0; begin < known; begin += 32) {
                const auto   bits = static_cast<uint32_t>(mask_[begin / 32]);
                const size_t end  = std::min(begin + 32, known);
                if (bits == 0) {
                    std::fill(logits + begin, logits + end, never);
                } else if (bits != UINT32_MAX) {
                    for (size_t i = begin; i < end; ++i) logits[i] = bits >> (i - begin) & 1 ? logits[i] : never;
                }
            }
        }
        // Models often have more logits than their tokenizer has tokens.
        std::fill(logits + known, logits + count, never);
    }

private:
    std::shared_ptr<Compiler> compiler_;
    xgrammar::GrammarMatcher  matcher_;
    size_t                    seen_;
    std::vector<int32_t>      mask_;
};

// `compile` makes the grammar. `ignore`: goes on in spite of warnings.
template <typename F> LogitsProcessorFactory factory(F compile, bool ignore = false) {
    return [compile = std::move(compile), ignore](const GenerationContext & context) -> std::shared_ptr<LogitsProcessor> {
        if (!context.tokenizer) throw Error("a grammar needs the tokenizer of the model");
        const auto               compiler = compiler_for(context);
        std::vector<std::string> found;
        struct Collect {
            explicit Collect(std::vector<std::string> & to) { warnings = &to; }
            ~Collect() { warnings = nullptr; }
        };
        try {
            const auto grammar = [&] {
                const Collect collect(found);
                return compile(compiler->compiler);
            }();
            // What has a warning does not stay in XGrammar's cache, which would not give it again.
            if (!found.empty()) compiler->compiler.ClearCache();
            if (!found.empty() && !ignore) throw Error(found.front());
            return std::make_shared<GrammarProcessor>(compiler, grammar, context.prompt.size());
        } catch (const std::exception & e) {
            throw Error(std::string("the grammar cannot be used: ") + e.what());
        }
    };
}

// XGrammar ignores these without a word.
void check_keywords(const Json & schema, int depth = 0) {
    if (depth > 200) throw Error("the JSON schema is nested too deeply");
    if (!schema.is_object()) return;
    const auto refuse = [](const std::string & what) { throw Error("the JSON schema has \"" + what + "\", which cannot be enforced; see JsonOptions::ignore_unsupported"); };
    for (const char * keyword : { "not", "if", "then", "else", "dependentRequired", "dependentSchemas", "uniqueItems", "contains", "minContains", "maxContains" }) {
        const auto it = schema.find(keyword);
        if (it != schema.end() && *it != Json(false)) refuse(keyword);
    }
    static const std::set<std::string> formats{ "email", "date", "time", "date-time", "duration", "hostname", "ipv4", "ipv6", "uuid", "uri", "uri-reference", "uri-template", "json-pointer", "relative-json-pointer" };
    if (const auto it = schema.find("format"); it != schema.end() && it->is_string() && !formats.count(it->get<std::string>())) refuse("format\": \"" + it->get<std::string>());
    for (const char * key : { "properties", "patternProperties", "$defs", "definitions" }) { // names and schemas
        if (const auto it = schema.find(key); it != schema.end() && it->is_object()) {
            for (const auto & s : *it) check_keywords(s, depth + 1);
        }
    }
    for (const char * key : { "allOf", "anyOf", "oneOf", "prefixItems", "items", "additionalProperties", "unevaluatedProperties", "unevaluatedItems", "propertyNames" }) {
        const auto it = schema.find(key);
        if (it == schema.end()) continue;
        if (it->is_array()) {
            for (const auto & s : *it) check_keywords(s, depth + 1);
        } else {
            check_keywords(*it, depth + 1);
        }
    }
}

} // namespace

LogitsProcessorFactory json_schema(std::string schema, JsonOptions o) {
    const Json parsed = Json::parse(schema, nullptr, false);
    if (parsed.is_discarded()) throw Error("the JSON schema is not valid JSON");
    if (!o.ignore_unsupported) check_keywords(parsed);
    return factory(
        [schema = std::move(schema), o](xgrammar::GrammarCompiler & c) {
            const bool free = o.max_whitespace > 0;
            return c.CompileJSONSchema(schema, free, std::nullopt, std::nullopt, !o.additional, free ? std::optional<int>(static_cast<int>(o.max_whitespace)) : std::nullopt, o.any_order);
        },
        o.ignore_unsupported);
}

LogitsProcessorFactory json_object(size_t max_whitespace) {
    JsonOptions options;
    options.max_whitespace = max_whitespace;
    options.additional     = true;
    return json_schema(R"({"type": "object"})", options);
}

LogitsProcessorFactory regex(std::string pattern) {
    return factory([pattern = std::move(pattern)](xgrammar::GrammarCompiler & c) { return c.CompileRegex(pattern); });
}

LogitsProcessorFactory grammar(std::string ebnf, std::string root) {
    return factory([ebnf = std::move(ebnf), root = std::move(root)](xgrammar::GrammarCompiler & c) { return c.CompileGrammar(ebnf, root); });
}

LogitsProcessorFactory lark_grammar(std::string text) {
    return factory([text = std::move(text)](xgrammar::GrammarCompiler & c) { return c.CompileLark(text); });
}

LogitsProcessorFactory structural_tag(std::string json) {
    return factory([json = std::move(json)](xgrammar::GrammarCompiler & c) { return c.CompileStructuralTag(json); });
}

} // namespace transformers

// What XGRAMMAR_LOG_CUSTOMIZE asks for.
namespace xgrammar {

[[noreturn]] void LogFatalImpl(const std::string &, int, const std::string & message);
void              LogMessageImpl(const std::string &, int, int, const std::string & message);

void LogFatalImpl(const std::string &, int, const std::string & message) { throw transformers::Error(message); }
void LogMessageImpl(const std::string &, int, int, const std::string & message) {
    if (transformers::warnings) transformers::warnings->push_back(message);
}

} // namespace xgrammar
