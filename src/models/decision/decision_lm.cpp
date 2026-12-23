#include "core/register.h"
#include "models/decision/common.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace transformers::decision {

namespace {

const std::string kMark = "<|mark|>", kSplit = "<|split|>"; // written by templates: where an answer is read, and where the text is divided
const std::string kBegin = "\U000F0000", kEnd = "\U000F0001"; // around control tokens in the texts of the request

// The prompt of models without a template, as in transformers (Apache-2.0, the Hugging Face team), as the message of a user
const char kPrompt[] = R"(
{%- macro text(x) %}{{ "" if x is none else x if x is string else x|tojson }}{% endmacro -%}
{%- set first = text(question.instructions) -%}
{%- set ns = namespace(lines=([first] if first else [])) -%}
{%- for option in question.options -%}
    {%- set label, answer = question.labels[loop.index0], text(question.descriptions[loop.index0]) -%}
    {%- if question.type == "noul" -%}
        {%- set answer = answer or (option if question.labels|join(",") != "Yes,No" else "") -%}
        {%- set ns.lines = ns.lines + ([label ~ ": " ~ answer] if answer else []) -%}
    {%- else -%}
        {%- set answer = (option ~ ": " ~ answer if answer else option) if question.type == "choice" else answer -%}
        {%- set ns.lines = ns.lines + [label ~ ". " ~ answer] -%}
    {%- endif -%}
{%- endfor -%}
{{- text(state) ~ "\n\n" ~ ns.lines|join("\n") ~ "\n" -}}
{%- if question.type == "noul" -%}
    {{- "Answer " ~ question.labels[0] ~ " or " ~ question.labels[1] ~ " only." -}}
{%- else -%}
    {%- set kind = "letter" if question.labels|join == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: question.labels|length] else "label" -%}
    {{- "Answer with the " ~ kind ~ " of the " ~ ("option" if question.type == "choice" else "level") -}}
    {{- " that fits best (" ~ question.labels[0] ~ " to " ~ question.labels[-1] ~ ") only." -}}
{%- endif -%}
)";

// Whether a template uses a variable: outside of strings, and not as an attribute.
bool reads(const std::string & source, const std::string & name) {
    char tag = 0, quote = 0; // inside of a tag, and of a string in it
    for (size_t i = 0; i < source.size(); ++i) {
        const char c = source[i];
        if (!tag) {
            if (c == '{' && i + 1 < source.size() && (source[i + 1] == '{' || source[i + 1] == '%')) tag = source[++i];
        } else if (quote) {
            if (c == '\\') ++i;
            else if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if ((c == '}' || c == '%') && i + 1 < source.size() && source[i + 1] == '}') {
            tag = 0;
            ++i;
        } else if (source.compare(i, name.size(), name) == 0) {
            const auto word = [](char x) { return x == '_' || (x >= '0' && x <= '9') || (x >= 'a' && x <= 'z') || (x >= 'A' && x <= 'Z'); };
            if (!word(source[i - 1]) && source[i - 1] != '.' && (i + name.size() == source.size() || !word(source[i + name.size()]))) return true;
        }
    }
    return false;
}

// A language model with a decision.json: the options have labels that are one token, and their logits after the prompt are
// the scores. This is how transformers does it, and with the type "nimble", how llama.cpp does.
class DecisionLM final : public DecisionModel {
public:
    explicit DecisionLM(ModelContext & context) : lm_(context.load<CausalLanguageModel>()), tokenizer_(context.tokenizer()), config_(context.json("decision.json")) {
        const auto type = config_.find("type");
        nimble_         = type != config_.end() && *type == "nimble";
        if (type != config_.end() && !type->is_null() && !nimble_) throw Error("unknown type of decision.json: " + type->dump());
        if (config_.contains("adapter") && !config_["adapter"].is_null()) throw Error("a decision model with an adapter is not supported: merge it into the graph");
        if (const auto it = config_.find("chat_template"); it != config_.end() && it->is_string()) template_ = it->get<std::string>();
        else template_ = tokenizer_->chat_template("systemone");
        if (const auto it = config_.find("noul_options"); it != config_.end() && it->is_array()) true_first_ = it->at(0) == "true";
        if (const auto it = config_.find("sanitize_control_tokens"); it != config_.end() && it->is_boolean()) sanitize_ = it->get<bool>();
        traits_.min_options = 1;
        if (sanitize_) find_control_tokens();
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & given) override {
        Decision::Input input = given;
        if (!sanitize_) {
            const auto clean = [](const std::string & s) { return replace_text(replace_text(s, kMark, ""), kSplit, ""); };
            input.state      = map_texts(input.state, clean, true);
            for (auto & q : input.questions) q = map_texts(q, clean, true);
        }
        std::vector<Asked> asked;
        Json               all = Json::array();
        for (const auto & q : input.questions) {
            asked.push_back(ask(q));
            all.push_back(asked.back().variables);
        }
        const bool together = !nimble_ && template_ && reads(*template_, "questions");

        Scores       out;
        DecoderCache cache; // questions about the same state begin with the same tokens
        for (size_t i = 0; i < asked.size(); i += together ? asked.size() : 1) {
            const Json   shown  = nimble_ || together ? all : Json::array({ all[i] });
            const auto   prompt = encode_prompt(render(input.state, asked[i].variables, shown));
            const size_t count  = together ? asked.size() : 1;
            if (prompt.marks.size() < count) throw Error("the template marks " + std::to_string(prompt.marks.size()) + " of " + std::to_string(count) + " questions");
            for (size_t k = 0; k < count; ++k) {
                if (!prompt.marks[k]) throw Error("the template marks the beginning of the prompt");
                const Tensor logits = lm_->decoder().begin(cache, { first(prompt.ids, prompt.marks[k]) }, prompt.ids.size());
                out.options.push_back(scores_of(input.questions[i + k], asked[i + k], logits));
            }
            out.input_tokens += prompt.ids.size();
        }
        return out;
    }

private:
    struct Asked {
        Json                variables; // for the template
        std::vector<size_t> order;     // of the options in it
        Ids                 labels;
    };
    struct Prompt {
        Ids                 ids;
        std::vector<size_t> marks; // how many tokens are before each
    };

    Asked ask(const Question & q) const {
        std::vector<std::string> labels;
        if (const auto it = config_.find("labels"); it != config_.end() && it->is_object()) labels = it->value(name_of(q.type), labels);
        if (labels.empty() && q.type == Type::noul) labels = { "Yes", "No" };
        if (labels.empty()) {
            for (char c = 'A'; c <= 'Z'; ++c) labels.emplace_back(1, c);
        }
        if (q.options.size() > labels.size()) throw Error("questions." + q.name + ": the model has only " + std::to_string(labels.size()) + " labels");
        labels.resize(q.options.size());

        Asked out;
        for (size_t i = 0; i < q.options.size(); ++i) out.order.push_back(q.type == Type::noul && true_first_ ? 1 - i : i);
        Json options = Json::array(), descriptions = Json::array();
        for (const size_t i : out.order) {
            options.push_back(q.options[i].key);
            descriptions.push_back(q.options[i].description ? Json(*q.options[i].description) : Json());
        }
        for (const auto & label : labels) {
            const Ids ids = encode(*tokenizer_, label);
            if (ids.size() != 1 || std::find(out.labels.begin(), out.labels.end(), ids[0]) != out.labels.end()) throw Error("the label '" + label + "' is not a token of its own");
            out.labels.push_back(ids[0]);
        }
        out.variables = { { "name", q.name }, { "type", name_of(q.type) }, { "instructions", q.instructions }, { "options", options }, { "labels", labels }, { "descriptions", descriptions } };
        return out;
    }

    std::vector<double> scores_of(const Question & q, const Asked & asked, const Tensor & logits) const {
        auto         scores      = pick(logits, 0, asked.labels);
        const size_t n           = scores.size();
        const auto   temperature = config_.value("temperature", nlohmann::json::object());
        double       t           = number(temperature, name_of(q.type), 1);
        if (nimble_) {
            t               = number(temperature, std::string(name_of(q.type)) + (n <= 2 ? ".2" : n <= 5 ? ".3_5" : n <= 10 ? ".6_10" : ".11"), t);
            const auto bias = config_.value("score_bias", nlohmann::json::object());
            for (size_t i = 0; q.type == Type::score && i < n; ++i) scores[i] += number(bias, std::to_string(n) + "." + std::to_string(i), 0);
        }
        if (!(t > 0)) throw Error("the temperature of decision.json must be more than 0");
        std::vector<double> out(n);
        for (size_t i = 0; i < n; ++i) out[asked.order[i]] = scores[i] / t;
        return out;
    }

    std::string render(const Json & state, const Json & question, const Json & questions) const {
        const auto  mark = [&](const std::string & s) { return sanitize_ ? mark_control_tokens(s) : s; };
        Json        variables{ { "state", map_texts(state, mark) }, { "question", map_texts(question, mark) }, { "questions", map_texts(questions, mark) }, { "enable_thinking", false } };
        ChatOptions options;
        std::string content;
        if (template_) {
            options.chat_template = *template_;
        } else {
            ChatOptions generic;
            generic.chat_template = kPrompt;
            generic.variables     = variables.dump();
            content               = tokenizer_->apply_chat_template("[]", generic);
            variables             = { { "enable_thinking", false } };
        }
        options.add_generation_prompt = true;
        options.variables             = variables.dump();
        return tokenizer_->apply_chat_template(Json::array({ { { "role", "user" }, { "content", content } } }).dump(), options);
    }

    void find_control_tokens() {
        const std::string source = template_ ? *template_ : tokenizer_->chat_template().value_or("");
        const auto        plain  = tokenizer_->vocab(false);
        for (const auto & [token, id] : tokenizer_->vocab(true)) {
            const bool added = !plain.count(token);
            if (!token.empty() && (tokenizer_->is_special(id) || (added && !trim(token).empty() && source.find(token) != std::string::npos))) control_.insert(token);
        }
        control_.insert(kMark);
        control_.insert(kSplit);
        for (const auto & token : control_) longest_ = std::max(longest_, token.size());
    }

    // The longest control token at a place; 0: none
    size_t control_at(const std::string & text, size_t at) const {
        auto it = control_.upper_bound(text.substr(at, longest_)); // what is a beginning of the text is before it
        while (it != control_.begin()) {
            --it;
            if (text.compare(at, it->size(), *it) == 0) return it->size();
            if ((*it)[0] != text[at]) break;
        }
        return 0;
    }

    std::string mark_control_tokens(const std::string & given) const {
        const std::string text = replace_text(replace_text(given, kBegin, ""), kEnd, "");
        std::string       out;
        for (size_t at = 0; at < text.size();) {
            if (const size_t size = control_at(text, at)) {
                out += kBegin + text.substr(at, size) + kEnd;
                at += size;
            } else {
                out += text[at++];
            }
        }
        return out;
    }

    // A part that is not the beginning comes after a line break, so that the tokenizer adds no space to it.
    Ids encode_part(const std::string & text, bool as_text, bool start) const {
        EncodeOptions options;
        options.add_special_tokens   = false;
        options.added_tokens_as_text = as_text;
        if (start) return tokenizer_->encode(text, std::nullopt, options).ids;
        const Ids line = encode(*tokenizer_, "\n"), ids = tokenizer_->encode("\n" + text, std::nullopt, options).ids;
        if (ids.size() < line.size() || !std::equal(line.begin(), line.end(), ids.begin())) return tokenizer_->encode(text, std::nullopt, options).ids;
        return { ids.begin() + static_cast<std::ptrdiff_t>(line.size()), ids.end() };
    }

    Prompt encode_prompt(const std::string & text) const {
        Prompt      out;
        std::string part;
        bool        start = true;
        const auto  end   = [&] {
            if (!part.empty()) append(out.ids, encode_part(part, false, start));
            if (!part.empty()) start = false;
            part.clear();
        };
        for (size_t at = 0; at < text.size();) {
            if (sanitize_ && text.compare(at, kBegin.size(), kBegin) == 0) {
                at += kBegin.size();
                const size_t size = control_at(text, at);
                if (!size || text.compare(at + size, kEnd.size(), kEnd) != 0) continue;
                end();
                const std::string token = text.substr(at, size);
                const Ids         ids   = encode_part(token, true, false);
                const auto        id    = tokenizer_->token_to_id(token);
                if (id && std::find(ids.begin(), ids.end(), *id) != ids.end()) throw Error("the tokenizer makes '" + token + "' of plain text");
                append(out.ids, ids);
                start = false;
                at += size + kEnd.size();
            } else if (sanitize_ && text.compare(at, kEnd.size(), kEnd) == 0) {
                at += kEnd.size();
            } else if (text.compare(at, kMark.size(), kMark) == 0) {
                end();
                start = false;
                out.marks.push_back(out.ids.size());
                at += kMark.size();
            } else if (text.compare(at, kSplit.size(), kSplit) == 0) {
                end();
                start = false;
                at += kSplit.size();
            } else {
                part += text[at++];
            }
        }
        end();
        if (out.marks.empty()) out.marks.push_back(out.ids.size());
        return out;
    }

    std::unique_ptr<CausalLanguageModel> lm_;
    std::shared_ptr<const Tokenizer>     tokenizer_;
    nlohmann::json                       config_;
    Traits                               traits_;
    std::optional<std::string>           template_;
    bool                                 nimble_ = false, true_first_ = true, sanitize_ = true;
    std::set<std::string>                control_;
    size_t                               longest_ = 0;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(decision_lm) {
    registry.add<DecisionModel>({
        "decision language model",
        [](const ModelContext & c) { return c.source().contains("decision.json") && c.supports<CausalLanguageModel>(); },
        [](ModelContext & c) { return std::make_unique<decision::DecisionLM>(c); },
    });
}

} // namespace transformers
