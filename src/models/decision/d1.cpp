#include "core/register.h"
#include "models/decision/prompt_templates.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers::decision {

namespace {

const char kTemplate[] =
    "<|startoftext|><|im_start|>user\n{% for image in images %}{{ image }}{% endfor %}{% if state is not none %}"
    "{% if state is string %}{{ state }}{% else %}{{ state | tojson(indent=2) }}{% endif %}{{ '\\n\\n\\nQUESTION:\\n' }}"
    "{% endif %}{{ instructions if instructions is string else instructions | tojson }}{% if type == 'choice' %}"
    "{{ '\\n\\nOptions:\\n' }}{% for o in options %}{{ o.label }} {% if o.description %}"
    "{{ o.description if o.description is string else o.description | tojson }}{% else %}{{ o.key | replace('_', ' ') }}"
    "{% endif %}{% if not loop.last %}{{ '\\n' }}{% endif %}{% endfor %}{{ '\\n\\nReply with the option code only.' }}"
    "{% elif type == 'noul' %}{% set ns = namespace(criteria=false) %}{% for o in options %}"
    "{% if o.description is not none %}{% set ns.criteria = true %}{% endif %}{% endfor %}{% if ns.criteria %}"
    "{% for o in options %}{{ '\\nYes: ' if o.key == 'true' else '\\nNo: ' }}{% if o.description is none %}None{% else %}"
    "{{ o.description if o.description is string else o.description | tojson }}{% endif %}{% endfor %}{% endif %}"
    "{{ '\\n\\nReply with yes or no only.' }}{% else %}{{ '\\n\\n' }}{% for o in options %}{{ o.key }}"
    " {{ o.description if o.description is string else o.description | tojson }}{{ '\\n' }}{% endfor %}"
    "{{ '\\nReply with a single digit 0-' }}{{ options | length - 1 }}{{ ' only.' }}{% endif %}"
    "{{ '<|im_end|>\\n<|im_start|>assistant\\n' }}";

// The code of each option, and the tokens that can answer with it
struct Codes {
    std::vector<std::string> texts;
    std::vector<Ids>         tokens;
};

void add_token(const Tokenizer & tokenizer, const std::string & text, Ids & to) {
    const Ids ids = encode(tokenizer, text);
    if (ids.size() == 1 && std::find(to.begin(), to.end(), ids[0]) == to.end()) to.push_back(ids[0]);
}

std::string two_digits(size_t n) { return (n < 10 ? "0" : "") + std::to_string(n); }
std::string letter(size_t n) { return std::string(1, static_cast<char>('A' + n)); }

// Taken in this order when a code is not a token of its own
std::vector<std::string> other_codes() {
    std::vector<std::string> out;
    for (size_t i = 0; i < 26; ++i) out.push_back(letter(i));
    for (size_t i = 0; i < 100; ++i) out.push_back(two_digits(i));
    for (char c = 'a'; c <= 'z'; ++c) out.emplace_back(1, c);
    for (size_t i = 0; i < 200; ++i) out.push_back("#" + std::to_string(i));
    for (size_t i = 0; i < 26 * 26; ++i) out.push_back(letter(i / 26) + letter(i % 26));
    return out;
}

// Levels have their number, noul has yes and no, and options have a letter; when there are more than letters, two digits,
// or with `letters` AA, AB, ...
Codes codes_of(const Tokenizer & tokenizer, const Question & q, bool letters) {
    Codes out;
    if (q.type != Type::choice) {
        for (const auto & o : q.options) {
            Ids tokens;
            const std::vector<std::string> forms = q.type == Type::score ? std::vector<std::string>{ o.key } : o.key == "true" ? std::vector<std::string>{ "yes", "Yes", "YES" } : std::vector<std::string>{ "no", "No", "NO" };
            for (const auto & form : forms) add_token(tokenizer, form, tokens);
            if (tokens.empty()) throw Error("the label '" + o.key + "' is not a token of its own");
            out.texts.push_back(o.key);
            out.tokens.push_back(std::move(tokens));
        }
        return out;
    }
    const bool named = std::all_of(q.options.begin(), q.options.end(), [](const auto & o) { return o.key.size() == 1 && ((o.key[0] >= 'A' && o.key[0] <= 'Z') || (o.key[0] >= 'a' && o.key[0] <= 'z')); });
    Ids        used;
    const auto take = [&](const std::string & code) {
        const Ids ids = encode(tokenizer, code);
        if (ids.size() != 1 || std::find(used.begin(), used.end(), ids[0]) != used.end()) return false;
        used.push_back(ids[0]);
        Ids tokens = ids;
        add_token(tokenizer, " " + code, tokens);
        out.texts.push_back(code);
        out.tokens.push_back(std::move(tokens));
        return true;
    };
    static const std::vector<std::string> others = other_codes();
    const size_t                          count  = q.options.size();
    for (size_t i = 0; i < count; ++i) {
        std::string code = letter(i % 26);
        if (named) code = q.options[i].key;
        else if (count > 26 && !letters) code = two_digits(i);
        else if (i >= 26) code = letter((i - 26) / 26) + letter((i - 26) % 26);
        if (!take(code) && std::none_of(others.begin(), others.end(), take)) throw Error("there are not enough tokens for " + std::to_string(count) + " options");
    }
    return out;
}

// The best token of each
std::vector<double> read(const Tensor & logits, const Codes & codes) {
    std::vector<double> out;
    for (const Ids & tokens : codes.tokens) {
        const auto values = pick(logits, 0, tokens);
        out.push_back(*std::max_element(values.begin(), values.end()));
    }
    return out;
}

// LFM2.5-VL that answers with the code of an option
class D1 final : public DecisionModel {
public:
    explicit D1(ModelContext & context) : lm_(context.load<CausalLanguageModel>()), tokenizer_(context.tokenizer()), template_(template_of(*tokenizer_, kTemplate)) { traits_.min_options = 1; }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        // The texts must not have the separator of the template.
        const auto   clean = [](const std::string & s) { return replace_text(s, kSeparator, " "); };
        const Json   state = map_texts(input.state, clean);
        Scores       out;
        DecoderCache cache;
        for (const auto & q : input.questions) {
            const Codes  codes  = codes_of(*tokenizer_, q, false);
            const Ids    ids    = encode_parts(*tokenizer_, render(*tokenizer_, template_, state, map_texts(q, clean), codes.texts));
            const Tensor logits = lm_->decoder().begin(cache, { ids }, ids.size());
            out.options.push_back(read(logits, codes));
            out.input_tokens += ids.size();
        }
        return out;
    }

private:
    std::unique_ptr<CausalLanguageModel> lm_;
    std::shared_ptr<const Tokenizer>     tokenizer_;
    std::string                          template_;
    Traits                               traits_;
};

// The one on LFM3, which has no cache and sees the whole prompt at once. It is told which tokens are of the question.
class LFM3D1 final : public DecisionModel {
public:
    explicit LFM3D1(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()), template_(template_of(*tokenizer_, "")) {
        if (template_.empty()) template_ = std::string(kTemplate) + "<think></think>";
        traits_.min_options = 1;
        traits_.confidence  = Traits::Confidence::probability;
        traits_.median      = true;
        width_              = static_cast<int64_t>(count(context.config().value("text_config", nlohmann::json::object()), "hidden_size", 2048));
        for (const auto & [token, id] : tokenizer_->vocab(true)) {
            if (token.size() > 1 && tokenizer_->is_special(id)) special_.push_back(token);
        }
        std::sort(special_.begin(), special_.end(), [](const auto & a, const auto & b) { return a.size() != b.size() ? a.size() > b.size() : a < b; });
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        const auto clean = [](const std::string & s) { return replace_text(s, kSeparator, " "); };
        const auto split = [&](const std::string & s) { return break_special(s); };
        const Json state = map_texts(map_texts(input.state, clean), split, true);
        Scores     out;
        for (const auto & q : input.questions) {
            const Codes       codes  = codes_of(*tokenizer_, q, true);
            const std::string prompt = render(*tokenizer_, template_, state, map_texts(map_texts(q, clean), split, true), codes.texts);
            const Ids         ids    = encode_parts(*tokenizer_, prompt);
            const std::string header = "\n\n\nQUESTION:\n";
            const size_t      at     = prompt.find(header);
            const size_t      before = at == std::string::npos ? 0 : ids.size() - std::min(ids.size(), encode_parts(*tokenizer_, prompt.substr(at + header.size())).size());

            const Shape shape{ 1, static_cast<int64_t>(ids.size()) };
            Ids         positions(ids.size()), questions(ids.size(), 1);
            for (size_t i = 0; i < ids.size(); ++i) positions[i] = static_cast<int64_t>(i);
            std::fill(questions.begin(), questions.begin() + static_cast<std::ptrdiff_t>(before), -1);
            ValueMap values = graph_.batch({ { ids, {} } }, 0);
            graph_.set(values, "position_ids", shape, positions);
            graph_.set(values, "question_ids", shape, questions);
            graph_.set(values, "slot_positions", { 1 }, { static_cast<int64_t>(ids.size()) - 1 });
            for (const char * media : { "image_features", "video_features", "audio_features" }) values[media] = make_value(Tensor(DType::f32, { 0, width_ }));
            out.options.push_back(read(graph_.logits(values), codes));
            out.input_tokens += ids.size();
        }
        return out;
    }

private:
    // With a space of no width in every special token, until there is none
    std::string break_special(std::string text) const {
        for (;;) {
            std::string next;
            for (size_t at = 0; at < text.size();) {
                const auto found = std::find_if(special_.begin(), special_.end(), [&](const std::string & s) { return text.compare(at, s.size(), s) == 0; });
                if (found == special_.end()) {
                    next += text[at++];
                    continue;
                }
                size_t first = 1;
                while (first < found->size() && (static_cast<unsigned char>((*found)[first]) & 0xC0) == 0x80) ++first;
                next.append(*found, 0, first).append("\u200B").append(*found, first, std::string::npos);
                at += found->size();
            }
            if (next == text) return text;
            text = std::move(next);
        }
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    std::string                      template_;
    Traits                           traits_;
    int64_t                          width_;
    std::vector<std::string>         special_; // the longest first
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(d1) {
    registry.add<DecisionModel>({
        "d1",
        [](const ModelContext & c) { return decision::section(c, "d1") && c.has_type({ "lfm2_vl" }); },
        [](ModelContext & c) { return std::make_unique<decision::D1>(c); },
    });
    registry.add<DecisionModel>({
        "d1 on LFM3",
        [](const ModelContext & c) { return c.has_type({ "lfm3_vl", "lfm3_omni" }) && c.has_architecture("D1Model") && !c.source().contains("decision.json"); },
        [](ModelContext & c) { return std::make_unique<decision::LFM3D1>(c); },
    });
}

} // namespace transformers
