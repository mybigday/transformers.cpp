#include "core/register.h"
#include "models/decision/common.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers::decision {

namespace {

// A sequence for each question, with a logit for each [MASK]:
//   [CLS] type question: instructions [SEP] [MASK] option [MASK] option ... [SEP] state [SEP]
class Laya final : public DecisionModel {
public:
    explicit Laya(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()), config_(*section(context, "laya")) {
        head_length_        = count(config_, "head_max_len", 192);
        max_length_         = count(config_, "max_len", 512);
        split_words_        = config_.value("split_words", false);
        traits_.max_options = 64;
        mask_text_          = tokenizer_->special_token("mask_token").value_or("[MASK]");
        mask_               = token_id(*tokenizer_, mask_text_);
        cls_                = token_id(*tokenizer_, tokenizer_->special_token("cls_token").value_or("[CLS]"));
        sep_                = token_id(*tokenizer_, tokenizer_->special_token("sep_token").value_or("[SEP]"));
        pad_                = token_id(*tokenizer_, tokenizer_->special_token("pad_token").value_or("[PAD]"));
    }

    Traits traits() const override { return traits_; }

    Scores score(const Decision::Input & input) override {
        const Ids               state = read(text_of(input.state));
        std::vector<Graph::Row> rows;
        Ids                     types;
        for (const auto & q : input.questions) {
            std::vector<Ids> options;
            for (const auto & o : q.options) options.push_back(first(read(" " + option_text(q, o)), kMaxOption));
            rows.push_back(sequence(read(std::string(name_of(q.type)) + " question: " + text_of(q.instructions)), std::move(options), state));
            types.push_back(q.type == Type::choice ? 0 : q.type == Type::score ? 1 : 2);
        }
        ValueMap values = graph_.batch(rows, pad_, "marker_pos", "marker_mask");
        graph_.set(values, "qtype", { static_cast<int64_t>(rows.size()) }, types);
        const Tensor logits = graph_.logits(values);
        Scores       out;
        out.input_tokens = total_tokens(rows);
        for (size_t i = 0; i < rows.size(); ++i) out.options.push_back(first_of(logits, i, rows[i].positions.size(), temperature(input.questions[i].type, types[i], rows[i].positions.size())));
        return out;
    }

private:
    static constexpr size_t kMaxOption = 48;

    static std::string option_text(const Question & q, const Decision::Option & o) {
        const std::string description = o.description.value_or("");
        if (q.type == Type::score) return "level " + o.key + ": " + description;
        if (q.type == Type::choice) return description.empty() ? o.key : o.key + ": " + description;
        return o.key + ": " + (!description.empty() ? description : o.key == "true" ? "yes, the statement holds" : "no, the statement does not hold");
    }

    Ids read(const std::string & given) const {
        const std::string text = replace_text(given, mask_text_, " ");
        if (!split_words_ || text.empty()) return encode(*tokenizer_, text);
        // Some of these models learned from words that were encoded one by one.
        Ids out;
        for (size_t at = text[0] == ' ' ? 1 : 0; at <= text.size();) {
            const size_t end = std::min(text.find(' ', at), text.size());
            append(out, end > at ? encode(*tokenizer_, text.substr(at, end - at)) : first(encode(*tokenizer_, " "), 1));
            at = end + 1;
        }
        return out;
    }

    Graph::Row sequence(const Ids & head, std::vector<Ids> options, const Ids & state) const {
        for (auto & o : options) o.insert(o.begin(), mask_);
        const auto room = [&] {
            size_t used = 0;
            for (const auto & o : options) used += o.size();
            return static_cast<int64_t>(head_length_) - static_cast<int64_t>(used);
        };
        if (room() < 16) {
            const size_t each = std::max<size_t>(4, (std::max<size_t>(head_length_, 16) - 16) / options.size());
            for (auto & o : options) o = first(o, each);
        }
        Graph::Row out;
        out.ids = { cls_ };
        append(out.ids, first(head, static_cast<size_t>(std::max<int64_t>(8, room()))));
        out.ids.push_back(sep_);
        for (const auto & o : options) {
            out.positions.push_back(static_cast<int64_t>(out.ids.size()));
            append(out.ids, o);
        }
        out.ids.push_back(sep_);
        if (static_cast<size_t>(out.positions.back()) >= max_length_) throw Error("a question with its options has more than the " + std::to_string(max_length_) + " tokens that the model takes");
        append(out.ids, first(state, max_length_ > out.ids.size() + 1 ? max_length_ - out.ids.size() - 1 : 0));
        out.ids.push_back(sep_);
        out.ids = first(out.ids, max_length_);
        return out;
    }

    double temperature(Type type, int64_t number_of_type, size_t options) const {
        const auto by_options = config_.value("temperature_by_options", nlohmann::json::object());
        const auto by_type    = config_.value("temperature", nlohmann::json::array());
        const auto key        = bucket(type, options);
        double     out        = 1;
        if (by_options.contains(key)) out = number(by_options, key, 1);
        else if (by_type.is_array() && static_cast<size_t>(number_of_type) < by_type.size() && by_type[static_cast<size_t>(number_of_type)].is_number()) out = by_type[static_cast<size_t>(number_of_type)].get<double>();
        return std::clamp(out, 0.5, 5.0);
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    nlohmann::json                   config_;
    Traits                           traits_;
    std::string                      mask_text_;
    int64_t                          cls_, sep_, mask_, pad_;
    size_t                           head_length_, max_length_;
    bool                             split_words_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(laya) {
    registry.add<DecisionModel>({
        "laya",
        [](const ModelContext & c) { return decision::section(c, "laya") != nullptr; },
        [](ModelContext & c) { return std::make_unique<decision::Laya>(c); },
    });
}

} // namespace transformers
