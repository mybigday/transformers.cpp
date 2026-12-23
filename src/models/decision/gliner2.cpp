#include "core/register.h"
#include "models/decision/common.h"
#include "utils/string.h"
#include "utils/unicode.h"

namespace transformers::decision {

namespace {

// GLiNER2 as a classifier, with all questions in one sequence and a logit for each [L]:
//   ( [P] instructions ( [L] option [L] option ... ) ) [SEP_STRUCT] ( [P] ... ) [SEP_TEXT] state
class Gliner2 final : public DecisionModel {
public:
    explicit Gliner2(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()) {
        const auto & c      = *section(context, "gliner2");
        temperature_        = number(c, "temperature", 1);
        max_state_          = count(c, "max_state_tokens", 896); // `max_len` of the file is no limit of the model
        traits_.max_options = count(c, "max_options", 64);
        prompt_             = token_id(*tokenizer_, "[P]");
        label_              = token_id(*tokenizer_, "[L]");
        next_               = token_id(*tokenizer_, "[SEP_STRUCT]");
        text_               = token_id(*tokenizer_, "[SEP_TEXT]");
        open_               = encode(*tokenizer_, "(");
        close_              = encode(*tokenizer_, ")");
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        Graph::Row       row;
        std::vector<Ids> groups;
        for (const auto & q : input.questions) {
            if (!groups.empty()) row.ids.push_back(next_);
            append(row.ids, open_);
            row.ids.push_back(prompt_);
            std::string prompt = text_of(q.instructions);
            if (q.type == Type::choice) {
                for (const auto & o : q.options) prompt += o.description ? " [DESCRIPTION] " + o.key + ": " + *o.description : "";
            }
            append(row.ids, encode(*tokenizer_, prompt));
            append(row.ids, open_);
            Ids group;
            for (const auto & o : q.options) {
                group.push_back(static_cast<int64_t>(row.positions.size()));
                row.positions.push_back(static_cast<int64_t>(row.ids.size()));
                row.ids.push_back(label_);
                append(row.ids, encode(*tokenizer_, q.type == Type::noul ? (o.key == "true" ? "yes" : "no") : q.type == Type::score ? o.description.value_or("") : o.key));
            }
            append(row.ids, close_);
            append(row.ids, close_);
            groups.push_back(std::move(group));
        }
        row.ids.push_back(text_);
        if (row.ids.size() > kMaxLength) throw Error("the questions have " + std::to_string(row.ids.size()) + " tokens, more than the " + std::to_string(kMaxLength) + " that the model takes");
        append(row.ids, first(words(text_of(input.state)), std::min(max_state_, kMaxLength - row.ids.size())));

        const Tensor logits = graph_.logits(graph_.batch({ row }, 0, "marker_positions"));
        Scores       out;
        out.input_tokens = row.ids.size();
        for (const auto & group : groups) out.options.push_back(pick(logits, 0, group, temperature_));
        return out;
    }

private:
    static constexpr size_t kMaxLength = 1024;

    // The words in lowercase, each of them encoded alone
    Ids words(const std::string & given) const {
        static const unicode::Regex regex(R"((?i)(?:https?://\S+|www\.\S+)|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[a-z0-9_]+|[\p{L}\p{M}\p{N}_]+(?:[-_][\p{L}\p{M}\p{N}_]+)*|\S)");
        std::string                 text = trim(unicode::sanitize(given));
        if (text.empty() || !(ends_with(text, ".") || ends_with(text, "!") || ends_with(text, "?"))) text += ".";
        std::vector<unicode::Regex::Match> found;
        unicode::Regex::Matcher(regex).find_all(text, found);
        Ids out;
        for (const auto & m : found) {
            std::string word;
            unicode::for_each(std::string_view(text).substr(m.start, m.end - m.start), [&](char32_t c, size_t, size_t) { unicode::append(word, unicode::lowercase(c)); });
            append(out, encode(*tokenizer_, word));
        }
        return out;
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    Traits                           traits_;
    int64_t                          prompt_, label_, next_, text_;
    Ids                              open_, close_;
    size_t                           max_state_;
    double                           temperature_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(gliner2) {
    registry.add<DecisionModel>({
        "gliner2",
        [](const ModelContext & c) { return decision::section(c, "gliner2") != nullptr; },
        [](ModelContext & c) { return std::make_unique<decision::Gliner2>(c); },
    });
}

} // namespace transformers
