#include "core/register.h"
#include "models/decision/common.h"

namespace transformers::decision {

namespace {

// All questions in one sequence:  [CLS] [STATE] state [Q] instructions [OPT] option [OPT] ... [Q] ... [SEP]
// The graph also gets the number of the part that each token is of, and pairs of an option and its question.
class OpenJev final : public DecisionModel {
public:
    explicit OpenJev(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()) {
        const auto & c = *section(context, "open_jev");
        max_state_     = count(c, "max_state_tokens", 256);
        max_length_    = count(c, "max_len", 512);
        temperature_   = number(c, "temperature", 1.05);
        cls_           = token_id(*tokenizer_, "[CLS]");
        sep_           = token_id(*tokenizer_, "[SEP]");
        state_         = token_id(*tokenizer_, "[STATE]");
        question_      = token_id(*tokenizer_, "[Q]");
        option_        = token_id(*tokenizer_, "[OPT]");
    }

    Scores score(const Decision::Input & input) override {
        int64_t pairs = 0;
        for (const auto & q : input.questions) pairs += static_cast<int64_t>(q.options.size());
        Ids              ids, part, pair_question, pair_option; // of the questions
        std::vector<Ids> groups;
        const auto       add = [&](int64_t marker, const std::string & text, int64_t number) {
            const Ids tokens = encode(*tokenizer_, text);
            ids.push_back(marker);
            part.push_back(-1);
            append(ids, tokens);
            part.resize(ids.size(), number);
        };
        for (size_t i = 0; i < input.questions.size(); ++i) {
            const auto &  q      = input.questions[i];
            const int64_t number = pairs + static_cast<int64_t>(i);
            add(question_, text_of(q.instructions), number);
            Ids group;
            for (const auto & o : q.options) {
                const auto at = static_cast<int64_t>(pair_option.size());
                add(option_, q.type == Type::noul ? (o.key == "true" ? "yes" : "no") : q.type == Type::score ? o.description.value_or("") : o.description ? o.key + ": " + *o.description : o.key, at);
                pair_question.push_back(number);
                pair_option.push_back(at);
                group.push_back(at);
            }
            groups.push_back(std::move(group));
        }
        if (ids.size() + 3 > max_length_) throw Error("the questions have " + std::to_string(ids.size() + 3) + " tokens, more than the " + std::to_string(max_length_) + " that the model takes");

        Ids all{ cls_, state_ };
        append(all, first(encode(*tokenizer_, text_of(input.state)), std::min(max_state_, max_length_ - ids.size() - 3)));
        Ids parts(all.size(), -1);
        append(all, ids);
        append(parts, part);
        all.push_back(sep_);
        parts.push_back(-1);

        const Shape length{ 1, static_cast<int64_t>(all.size()) };
        ValueMap    values = graph_.batch({ { all, {} } }, 0);
        graph_.set(values, "seg", length, parts);
        graph_.set(values, "pair_q", { 1, pairs }, pair_question);
        graph_.set(values, "pair_opt", { 1, pairs }, pair_option);
        const Tensor logits = graph_.logits(values);
        Scores       out;
        out.input_tokens = all.size();
        for (const auto & group : groups) out.options.push_back(pick(logits, 0, group, temperature_));
        return out;
    }

private:
    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    int64_t                          cls_, sep_, state_, question_, option_;
    size_t                           max_state_, max_length_;
    double                           temperature_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(open_jev) {
    registry.add<DecisionModel>({
        "open_jev",
        [](const ModelContext & c) { return decision::section(c, "open_jev") != nullptr; },
        [](ModelContext & c) { return std::make_unique<decision::OpenJev>(c); },
    });
}

} // namespace transformers
