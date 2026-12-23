#include "core/register.h"
#include "models/decision/common.h"

namespace transformers::decision {

namespace {

// All questions in one sequence, which the graph keeps apart. An option has its logit at its last token.
//   <state> state <question> instructions <option> option </option> ... <decide> <question> ...
class Kev final : public DecisionModel {
public:
    explicit Kev(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()) {
        const auto & c  = *section(context, "kev");
        const auto   id = [&](const char * name, const char * usual) {
            const auto ids = c.value("delimiter_ids", nlohmann::json::object()), names = c.value("delimiters", nlohmann::json::object());
            return ids.contains(name) ? ids[name].get<int64_t>() : token_id(*tokenizer_, names.value(name, usual));
        };
        state_              = id("state", "<|fim_prefix|>");
        question_           = id("question", "<|fim_middle|>");
        option_start_       = id("option_start", "<|box_start|>");
        option_end_         = id("option_end", "<|box_end|>");
        decide_             = id("decide", "<|fim_suffix|>");
        max_state_          = count(c, "max_state_tokens", 8192);
        max_length_         = count(c, "max_branch_tokens", 8192);
        traits_.min_options = 1;
        traits_.max_options = count(c, "max_options", 255);
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        const auto       read = [&](const std::string & text) { return encode(*tokenizer_, escape_special(text)); };
        std::vector<Ids> branches, ends;
        size_t           longest = 0;
        for (const auto & q : input.questions) {
            Ids branch{ question_ }, at;
            append(branch, read(text_of(q.instructions)));
            for (const auto & option : q.options) {
                branch.push_back(option_start_);
                append(branch, read(option_text(q, option)));
                at.push_back(static_cast<int64_t>(branch.size()));
                branch.push_back(option_end_);
            }
            branch.push_back(decide_);
            longest = std::max(longest, branch.size());
            branches.push_back(std::move(branch));
            ends.push_back(std::move(at));
        }
        if (longest + 1 > max_length_) throw Error("a question has " + std::to_string(longest) + " tokens, more than the model takes");

        Graph::Row row;
        row.ids = { state_ };
        append(row.ids, first(read(text_of(input.state)), std::min(max_state_, max_length_ - 1 - longest)));
        for (size_t i = 0; i < branches.size(); ++i) {
            for (auto & at : ends[i]) at += static_cast<int64_t>(row.ids.size());
            append(row.ids, branches[i]);
        }
        const Tensor logits = graph_.logits(graph_.batch({ row }, 0));
        Scores       out;
        out.input_tokens = row.ids.size();
        for (const auto & at : ends) out.options.push_back(pick(logits, 0, at));
        return out;
    }

private:
    static std::string option_text(const Question & q, const Decision::Option & option) {
        if (q.type == Type::noul) return option.key == "true" ? "yes" : "no";
        if (q.type == Type::score) return option.description.value_or("");
        return option.description ? option.key + ": " + *option.description : option.key;
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    Traits                           traits_;
    int64_t                          state_, question_, option_start_, option_end_, decide_;
    size_t                           max_state_, max_length_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(kev) {
    registry.add<DecisionModel>({
        "kev",
        [](const ModelContext & c) { return decision::section(c, "kev") != nullptr; },
        [](ModelContext & c) { return std::make_unique<decision::Kev>(c); },
    });
}

} // namespace transformers
