#include "core/register.h"
#include "models/decision/common.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers::decision {

namespace {

// Strands Decider: a prompt for each question, with the options as a numbered list. The last token of an option is
// compared with the last one of all, <answer>.
class Decider final : public DecisionModel {
public:
    explicit Decider(ModelContext & context) : graph_(context), tokenizer_(context.tokenizer()), config_(*section(context, "decider")) {
        max_length_ = count(config_, "max_length", 4096);
        fraction_   = number(config_, "max_question_fraction", 0.75);
        if (max_length_ < 2 || !(fraction_ > 0 && fraction_ <= 1)) throw Error("invalid configuration of the decider");
    }

    Scores score(const Decision::Input & input) override {
        std::vector<Graph::Row> rows;
        size_t                  longest = 1;
        for (const auto & q : input.questions) {
            rows.push_back(read(q));
            longest = std::max(longest, rows.back().ids.size());
        }
        // The question has the first claim on the room, and loses its beginning.
        const size_t room  = std::min(longest, std::max<size_t>(1, static_cast<size_t>(static_cast<double>(max_length_) * fraction_)));
        const Ids    state = first(encode(*tokenizer_, "<state>\n" + plain(input.state) + "\n</state>\n"), std::max<size_t>(1, max_length_ - room));
        Ids          ends;
        for (auto & row : rows) {
            const size_t cut = row.ids.size() > room ? row.ids.size() - room : 0;
            for (auto & at : row.positions) {
                if (at < static_cast<int64_t>(cut)) throw Error("a question has more tokens than the model takes");
                at += static_cast<int64_t>(state.size()) - static_cast<int64_t>(cut);
            }
            Ids ids = state;
            ids.insert(ids.end(), row.ids.begin() + static_cast<std::ptrdiff_t>(cut), row.ids.end());
            row.ids = std::move(ids);
            ends.push_back(static_cast<int64_t>(row.ids.size()) - 1);
        }
        ValueMap values = graph_.batch(rows, tokenizer_->pad_token_id().value_or(0), "option_pos");
        graph_.set(values, "answer_pos", { static_cast<int64_t>(rows.size()) }, ends);
        const Tensor logits  = graph_.logits(values);
        const auto   by_type = config_.value("temperature_by_kind", nlohmann::json::object());
        Scores       out;
        out.input_tokens = total_tokens(rows);
        for (size_t i = 0; i < rows.size(); ++i) out.options.push_back(first_of(logits, i, rows[i].positions.size(), number(by_type, name_of(input.questions[i].type), number(config_, "temperature", 1))));
        return out;
    }

private:
    static std::string plain(const Json & value) { return trim(value.is_string() ? value.get<std::string>() : value.dump(2)); }

    static std::string one_line(const std::string & text) {
        std::string out;
        for (const char c : text) {
            const bool space = c == ' ' || (c >= '\t' && c <= '\r');
            if (!space) out += c;
            else if (!out.empty() && out.back() != ' ') out += ' ';
        }
        return trim(out);
    }

    Graph::Row read(const Question & q) const {
        static const char * const kHeaders[] = { "Select exactly one option.", "Rate the state against the ordered levels below (lowest first).", "Decide whether the statement is true of the state." };
        std::string               text       = "<question type=\"" + std::string(name_of(q.type)) + "\">\n" + kHeaders[static_cast<size_t>(q.type)] + "\n" + plain(q.instructions) + "\n<options>";
        std::vector<Offsets>      lines;
        for (size_t i = 0; i < q.options.size(); ++i) {
            const auto & o           = q.options[i];
            const auto   description = one_line(o.description.value_or(q.type != Type::noul ? "" : o.key == "true" ? "the statement holds for this state" : "the statement does not hold for this state"));
            text += "\n";
            const size_t start = text.size();
            text += std::to_string(i + 1) + ". " + o.key + (description.empty() ? "" : " — " + description);
            lines.push_back({ start, text.size() });
        }
        text += "\n</options>\n</question>\n<answer>";

        EncodeOptions options;
        options.add_special_tokens = false;
        options.offsets            = true;
        const auto encoding        = tokenizer_->encode(text, std::nullopt, options);
        Graph::Row out;
        out.ids = encoding.ids;
        for (const auto & line : lines) {
            int64_t last = -1;
            for (size_t i = 0; i < encoding.size(); ++i) {
                const auto & o = encoding.offsets[i];
                if (o.end > o.start && o.start >= line.start && o.end <= line.end) last = static_cast<int64_t>(i);
            }
            if (last < 0) throw Error("an option has no tokens");
            out.positions.push_back(last);
        }
        return out;
    }

    Graph                            graph_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    nlohmann::json                   config_;
    size_t                           max_length_;
    double                           fraction_;
};

} // namespace

} // namespace transformers::decision

namespace transformers {

TFCPP_REGISTER(decider) {
    registry.add<DecisionModel>({
        "decider",
        [](const ModelContext & c) { return decision::section(c, "decider") != nullptr; },
        [](ModelContext & c) { return std::make_unique<decision::Decider>(c); },
    });
}

} // namespace transformers
