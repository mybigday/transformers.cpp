#include "core/register.h"
#include "models/decision/prompt_templates.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers::decision {

namespace {

const char kTemplate[] =
    "{% set ns = namespace(criteria=false) %}{% for o in options %}{% if o.description is not none %}"
    "{% set ns.criteria = true %}{% endif %}{% endfor %}{% for image in images %}{{ image }}{% endfor %}{{ sep }}"
    "<|startoftext|><|reserved_7|>{{ sep }}{{ mark_state }}{% if state is string %}{{ state }}{% elif state is not none %}"
    "{{ state | tojson }}{% elif audio %}{}{% endif %}{{ sep }}{{ mark_question }}"
    "<|reserved_8|>{{ instructions if instructions is string else instructions | tojson }}{% for o in options %}{{ sep }}"
    "<|reserved_9|><|mask|>{{ sep }}{{ mark_option }} {% if type == 'choice' and audio %}option_{% if loop.index0 < 10 %}"
    "00{% elif loop.index0 < 100 %}0{% endif %}{{ loop.index0 }}: {% if o.description is not none and o.description != '' %}"
    "{{ o.description if o.description is string else o.description | tojson }}{% else %}{{ o.key }}{% endif %}"
    "{% elif type == 'choice' %}{{ o.key }}{% if o.description is not none and o.description != '' %}"
    ": {{ o.description if o.description is string else o.description | tojson }}{% endif %}{% elif type == 'score' %}"
    "level {{ o.key }}: {{ o.description if o.description is string else o.description | tojson }}{% elif audio %}{{ o.key }}"
    ": {{ 'yes' if o.key == 'true' else 'no' }}{% else %}{{ o.key }}"
    ": {% if o.description is not none and o.description != '' %}"
    "{{ o.description if o.description is string else o.description | tojson }}{% elif images and not ns.criteria %}"
    "{{ 'yes' if o.key == 'true' else 'no' }}{% elif o.key == 'true' %}yes, the statement holds{% else %}"
    "no, the statement does not hold{% endif %}{% endif %}{{ sep }}<|reserved_10|>{% endfor %}{{ sep }}<|reserved_11|>";

// An encoder that sees a sequence for each question, with a logit for each <|mask|>. The question and the options have a
// budget of tokens, and the state gets the rest. Only text: its graphs for images and audio are not used.
class D1Omni final : public DecisionModel {
public:
    explicit D1Omni(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()), config_(*section(context, "d1_omni")), template_(template_of(*tokenizer_, kTemplate)) {
        max_length_         = count(config_, "max_length", 16384);
        mask_               = token_id(*tokenizer_, "<|mask|>");
        traits_.min_options = 1;
        traits_.max_options = 64;
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        // The texts must not have the marks of the template, nor special tokens.
        const auto clean        = [](const std::string & s) { return replace_text(s, "<<decision:", "<<decision "); };
        const Json state        = map_texts(map_texts(input.state, clean), escape_special, true);
        const auto temperatures = config_.value("temperatures", nlohmann::json::object());
        Scores     out;
        for (const auto & q : input.questions) { // one by one: padding would change the convolutions
            const auto   row   = sequence(render(*tokenizer_, template_, state, map_texts(map_texts(q, clean), escape_special, true), {}), q.options.size());
            const size_t count = row.positions.size();
            ValueMap     values = graph_.batch({ row }, 0, "marker_pos", "marker_mask");
            graph_.set(values, "prefix_len", { 1 }, { 0 });
            graph_.set(values, "qtype", { 1 }, { q.type == Type::choice ? 0 : q.type == Type::score ? 1 : 2 });
            out.options.push_back(first_of(graph_.logits(values), 0, count, number(temperatures, bucket(q.type, count), number(temperatures, name_of(q.type), 1))));
            out.input_tokens += row.ids.size();
        }
        return out;
    }

private:
    Graph::Row sequence(const std::string & prompt, size_t options) const {
        const auto   n      = static_cast<int64_t>(options);
        const auto   budget = std::max<int64_t>(96, std::min(24 * n + 32, static_cast<int64_t>(max_length_ / 2)));
        const auto   parts  = split(prompt);
        const auto   fail   = [] { return Error("the systemone template has an unexpected layout"); };
        Ids          head, state, tail;
        bool         had = false;
        if (!parts[0].empty()) throw fail();
        for (size_t i = 1; i < parts.size(); ++i) {
            const std::string & part = parts[i];
            if (starts_with(part, kState)) {
                if (had) throw fail();
                state = encode(*tokenizer_, part.substr(sizeof(kState) - 1));
                had   = true;
                continue;
            }
            Ids & to = had ? tail : head;
            if (starts_with(part, kInstructions)) append(to, first(encode(*tokenizer_, part.substr(sizeof(kInstructions) - 1)), static_cast<size_t>(budget)));
            else if (starts_with(part, kOption)) append(to, first(encode(*tokenizer_, part.substr(sizeof(kOption) - 1)), static_cast<size_t>(std::max<int64_t>(2, (budget - 3 * n) / n))));
            else append(to, encode(*tokenizer_, part));
        }
        if (!had) throw fail();
        const size_t used = head.size() + tail.size();
        Graph::Row   out;
        out.ids = std::move(head);
        append(out.ids, first(state, max_length_ > used ? max_length_ - used : 0));
        append(out.ids, tail);
        out.ids = first(out.ids, max_length_);
        for (size_t i = 0; i < out.ids.size(); ++i) {
            if (out.ids[i] == mask_) out.positions.push_back(static_cast<int64_t>(i));
        }
        if (out.positions.size() != options) throw Error("the options have more tokens than the model takes");
        return out;
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    nlohmann::json                   config_;
    std::string                      template_;
    Traits                           traits_;
    int64_t                          mask_;
    size_t                           max_length_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(d1_omni) {
    registry.add<DecisionModel>({
        "d1_omni",
        [](const ModelContext & c) { return c.has_type({ "d1_omni" }) && decision::section(c, "d1_omni"); },
        [](ModelContext & c) { return std::make_unique<decision::D1Omni>(c); },
    });
}

} // namespace transformers
