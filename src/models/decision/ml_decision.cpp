#include "core/register.h"
#include "models/decision/common.h"

#include <algorithm>

namespace transformers::decision {

namespace {

// A small classifier for one fixed question, such as one of scikit-learn: from the tokens of the state to the
// probabilities of its labels, which must be the options. The instructions are not read.
class MlDecision final : public DecisionModel {
public:
    explicit MlDecision(ModelContext & context) : graphs_(context.model({ { "model", "model" } })) {
        labels_ = context.config().value("ml_decision", nlohmann::json::object()).value("labels", std::vector<std::string>());
        if (labels_.size() < 2) throw Error("config.json must have ml_decision.labels");
        Session & graph = graphs_->session("model");
        if (graph.inputs().size() != 1) throw Error("an ml-decision graph must have one input");
        if (graph.inputs()[0].dtype == DType::string) throw Error("an ml-decision graph that reads text is not supported: export it with token ids as the input");
        size_t floats = 0;
        for (const auto & out : graph.outputs()) {
            const bool named = out.name == "probabilities" || out.name == "output_probability";
            const bool fits  = out.dtype == DType::f32 && !out.shape.empty() && (out.shape.back() <= 0 || out.shape.back() == static_cast<int64_t>(labels_.size()));
            if (!fits) continue;
            if (named) {
                output_ = out.name;
                floats  = 1;
                break;
            }
            output_ = out.name;
            ++floats;
        }
        if (floats != 1) throw Error("the ml-decision graph has no output 'probabilities' with a number for each label");
        tokenizer_ = context.tokenizer();
        if (const auto name = tokenizer_->special_token("unk_token")) unknown_ = tokenizer_->token_to_id(*name).value_or(0);
    }

    Scores score(const Decision::Input & input) override {
        for (const auto & q : input.questions) {
            const bool same = q.options.size() == labels_.size() && std::all_of(q.options.begin(), q.options.end(), [&](const auto & o) { return std::find(labels_.begin(), labels_.end(), o.key) != labels_.end(); });
            if (same) continue;
            std::string all;
            for (const auto & l : labels_) all += (all.empty() ? "" : ", ") + l;
            throw Error("questions." + q.name + ": the options must be the labels of the model: " + all);
        }
        Ids ids = encode(*tokenizer_, text_of(input.state));
        if (ids.empty()) ids = { unknown_ };
        const auto & in     = graphs_->session("model").inputs()[0];
        const Tensor values = to_float(*graphs_->run("model", { { in.name, make_value(to_integers(in.dtype, { 1, static_cast<int64_t>(ids.size()) }, ids)) } }, { output_ }).at(output_));
        Scores       out;
        out.probabilities = true;
        out.input_tokens  = ids.size();
        for (const auto & q : input.questions) {
            Ids places;
            for (const auto & o : q.options) places.push_back(std::find(labels_.begin(), labels_.end(), o.key) - labels_.begin());
            out.options.push_back(pick(values, 0, places));
        }
        return out;
    }

private:
    std::shared_ptr<Model>           graphs_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    std::vector<std::string>         labels_;
    std::string                      output_;
    int64_t                          unknown_ = 0;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(ml_decision) {
    registry.add<DecisionModel>({
        "ml-decision",
        [](const ModelContext & c) { return c.has_type({ "ml-decision" }) && c.has_graph("model") && !c.source().contains("decision.json"); },
        [](ModelContext & c) { return std::make_unique<decision::MlDecision>(c); },
    });
}

} // namespace transformers
