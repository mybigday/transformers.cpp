#include "core/register.h"
#include "models/decision/common.h"

namespace transformers::decision {

namespace {

// Decision 2.0 of the vLLM Semantic Router: a prompt for each question, in which the last token of an option is compared
// with the last one of all. The options are JSON with sorted keys.
class Decision2 final : public DecisionModel {
public:
    explicit Decision2(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()), config_(*section(context, "decision2")) {
        max_length_        = count(config_, "max_input_tokens", 8192);
        traits_.confidence = Traits::Confidence::entropy;
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        std::vector<Graph::Row> rows;
        Ids                     ends;
        for (const auto & q : input.questions) {
            Graph::Row row;
            row.ids = encode(*tokenizer_, "Context:\n" + sorted(input.state) + "\n\nTask type: " + name_of(q.type) + "\nQuestion:\n" + sorted(q.instructions) + "\nOptions:");
            for (const auto & o : q.options) {
                nlohmann::json description;
                if (o.description) description = *o.description;
                else if (q.type == Type::noul) description = o.key == "true" ? "Yes" : "No";
                append(row.ids, encode(*tokenizer_, "\n<option>\n" + nlohmann::json{ { "description", description }, { "key", o.key } }.dump() + "\n</option>"));
                row.positions.push_back(static_cast<int64_t>(row.ids.size()) - 1);
            }
            append(row.ids, encode(*tokenizer_, "\n\nSelect the single option best supported by the context and instructions.\nDecision:"));
            if (row.ids.size() > max_length_) throw Error("a question has " + std::to_string(row.ids.size()) + " tokens, more than the " + std::to_string(max_length_) + " that the model takes");
            ends.push_back(static_cast<int64_t>(row.ids.size()) - 1);
            rows.push_back(std::move(row));
        }
        ValueMap values = graph_.batch(rows, tokenizer_->pad_token_id().value_or(0), "option_pos");
        graph_.set(values, "answer_pos", { static_cast<int64_t>(rows.size()) }, ends);
        const Tensor logits = graph_.logits(values);
        const auto   biases = config_.value("score_bias", nlohmann::json::object());
        Scores       out;
        out.input_tokens = total_tokens(rows);
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t levels = rows[i].positions.size();
            auto         scores = first_of(logits, i, levels);
            if (const auto bias = biases.find(std::to_string(levels)); input.questions[i].type == Type::score && bias != biases.end() && bias->is_array()) {
                for (size_t k = 0; k < levels && k < bias->size(); ++k) scores[k] += (*bias)[k].is_number() ? (*bias)[k].get<double>() : 0;
            }
            out.options.push_back(std::move(scores));
        }
        return out;
    }

private:
    static std::string sorted(const Json & value) { return value.is_string() ? value.get<std::string>() : nlohmann::json::parse(value.dump()).dump(); }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    nlohmann::json                   config_;
    Traits                           traits_;
    size_t                           max_length_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(decision2) {
    registry.add<DecisionModel>({
        "decision2",
        [](const ModelContext & c) { return decision::section(c, "decision2") != nullptr; },
        [](ModelContext & c) { return std::make_unique<decision::Decision2>(c); },
    });
}

} // namespace transformers
