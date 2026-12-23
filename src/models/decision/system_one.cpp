#include "core/register.h"
#include "models/decision/common.h"
#include "utils/string.h"

namespace transformers::decision {

namespace {

// A classifier with one label, which reads a sequence for each option.
class SystemOne final : public DecisionModel {
public:
    explicit SystemOne(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()) {
        const auto & c      = *section(context, "system_one");
        max_length_         = count(c, "max_len", 384);
        temperature_        = number(c, "temperature", 1);
        head_               = c.value("state_prefix", "State:\n");
        tail_               = c.at("tail_template").get<std::string>();
        pad_                = static_cast<int64_t>(number(context.config(), "pad_token_id", static_cast<double>(tokenizer_->pad_token_id().value_or(0))));
        traits_.max_options = 128;
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        const Ids head = encode(*tokenizer_, head_ + text_of(input.state));
        Scores    out;
        for (const auto & q : input.questions) {
            std::vector<Graph::Row> rows;
            for (const auto & o : q.options) {
                const Ids tail = encode(*tokenizer_, fill(text_of(q.instructions), option_text(q, o)));
                Ids       ids  = first(head, max_length_ > tail.size() ? max_length_ - tail.size() : 0);
                ids.insert(ids.end(), tail.end() - static_cast<std::ptrdiff_t>(std::min(tail.size(), max_length_)), tail.end());
                rows.push_back({ std::move(ids), {} });
            }
            const Tensor        logits = graph_.logits(graph_.batch(rows, pad_));
            std::vector<double> scores;
            for (size_t i = 0; i < rows.size(); ++i) scores.push_back(first_of(logits, i, 1, temperature_)[0]);
            out.options.push_back(std::move(scores));
            out.input_tokens += total_tokens(rows);
        }
        return out;
    }

private:
    static std::string option_text(const Question & q, const Decision::Option & o) {
        if (q.type == Type::score) return o.description.value_or("");
        const std::string name = q.type == Type::choice ? o.key : o.key == "true" ? "yes" : "no";
        return o.description && !o.description->empty() ? name + ": " + *o.description : name;
    }

    std::string fill(const std::string & question, const std::string & option) const {
        std::string out;
        for (size_t at = 0; at < tail_.size();) {
            const std::string_view rest = std::string_view(tail_).substr(at);
            if (starts_with(rest, "{question}")) out += question, at += 10;
            else if (starts_with(rest, "{option}")) out += option, at += 8;
            else out += tail_[at++];
        }
        return out;
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    Traits                           traits_;
    std::string                      head_, tail_;
    int64_t                          pad_;
    size_t                           max_length_;
    double                           temperature_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(system_one) {
    registry.add<DecisionModel>({
        "system_one",
        [](const ModelContext & c) {
            const auto * s = decision::section(c, "system_one");
            return s && s->contains("tail_template");
        },
        [](ModelContext & c) { return std::make_unique<decision::SystemOne>(c); },
    });
}

} // namespace transformers
