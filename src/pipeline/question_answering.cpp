#include "core/register.h"
#include "math/softmax.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/string.h"

#include <algorithm>
#include <limits>

namespace transformers {

namespace {

class ExtractiveAnswerer final : public Pipeline<QuestionAnswering> {
public:
    explicit ExtractiveAnswerer(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<QuestionAnsweringModel>()) {}

    std::vector<Output> run_batch(const std::vector<Input> & inputs, const Options & options) override {
        if (options.top_k == 0 || options.max_answer_length == 0) throw Error("top_k and max_answer_length must be at least 1");
        EncodeOptions encode;
        encode.offsets               = true;
        encode.overflowing           = true;
        encode.truncation.strategy   = Truncation::Strategy::only_second;
        encode.truncation.max_length = tokenizer_->max_length() ? std::min(options.max_length, tokenizer_->max_length()) : options.max_length;
        encode.truncation.stride     = std::min(options.stride, encode.truncation.max_length / 2);

        std::vector<Output> out;
        for (const auto & input : inputs) {
            auto                  first = tokenizer_->encode(input.question, input.context, encode);
            std::vector<Encoding> parts = std::move(first.overflowing);
            parts.insert(parts.begin(), std::move(first));
            Output answers;
            float  none = std::numeric_limits<float>::max(); // the score of no answer, in the part that is most sure of one
            for (const auto & part : parts) {
                for (const auto & span : spans(part, options, none)) add(answers, input.context, part, span, options.align_to_words);
            }
            if (options.impossible_answer) answers.push_back({ "", none, 0, 0 });
            std::stable_sort(answers.begin(), answers.end(), [](const Answer & a, const Answer & b) { return a.score > b.score; });
            if (answers.size() > options.top_k) answers.resize(options.top_k);
            out.push_back(std::move(answers));
        }
        return out;
    }

private:
    using Answer = QuestionAnswering::Answer;

    struct Span {
        size_t first, last; // tokens
        float  score;
    };

    std::vector<Span> spans(const Encoding & part, const Options & options, float & none) const {
        auto logits = model_->logits(make_batch(*tokenizer_, { part }));
        if (logits.start.count() != part.size() || logits.end.count() != part.size()) throw Error("the model does not output two numbers for each token");
        // Only the context can be the answer. The first token stays in the softmax, since some models say with it that there
        // is no answer.
        const auto scores = [&](const Tensor & t) {
            std::vector<float> x(t.as<float>(), t.as<float>() + part.size());
            for (size_t i = 1; i < x.size(); ++i) {
                if (part.sequence_ids[i] != 1) x[i] = -std::numeric_limits<float>::infinity();
            }
            return math::softmax(x.data(), x.size());
        };
        auto start = scores(logits.start), end = scores(logits.end);
        none     = std::min(none, start[0] * end[0]);
        start[0] = end[0] = 0;

        std::vector<Span> out;
        const size_t      wanted = options.align_to_words ? options.top_k * 2 + 10 : options.top_k; // some can become the same words
        const auto        better = [](const Span & a, const Span & b) { return a.score > b.score; };
        for (size_t i = 0; i < start.size(); ++i) {
            if (part.sequence_ids[i] != 1) continue;
            for (size_t j = i; j < std::min(end.size(), i + options.max_answer_length); ++j) {
                if (part.sequence_ids[j] != 1) break;
                const Span span{ i, j, start[i] * end[j] };
                if (out.size() == wanted && !better(span, out.back())) continue;
                if (out.size() == wanted) out.pop_back();
                out.insert(std::upper_bound(out.begin(), out.end(), span, better), span);
            }
        }
        return out;
    }

    static void add(Output & answers, const std::string & context, const Encoding & part, const Span & span, bool words) {
        size_t start = part.offsets[span.first].start, end = part.offsets[span.last].end;
        if (words) {
            if (const auto w = part.word_to_offsets(part.word_ids[span.first], 1)) start = w->start;
            if (const auto w = part.word_to_offsets(part.word_ids[span.last], 1)) end = w->end;
        }
        const std::string text = context.substr(start, end - start);
        // The same answer, found more than once, is more likely.
        for (auto & a : answers) {
            if (lowercase_ascii(a.text) == lowercase_ascii(text)) {
                a.score += span.score;
                return;
            }
        }
        answers.push_back({ text, span.score, start, end });
    }

    std::shared_ptr<const Tokenizer>        tokenizer_;
    std::unique_ptr<QuestionAnsweringModel> model_;
};

} // namespace

TFCPP_REGISTER(question_answering) {
    registry.add<QuestionAnswering>({
        QuestionAnsweringModel::name,
        [](const ModelContext & c) { return c.supports<QuestionAnsweringModel>(); },
        [](ModelContext & c) { return std::make_unique<ExtractiveAnswerer>(c); },
    });
}

} // namespace transformers
