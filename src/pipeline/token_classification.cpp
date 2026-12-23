#include "core/register.h"
#include "math/softmax.h"
#include "pipeline/common/labels.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/string.h"

#include <algorithm>

namespace transformers {

namespace {

using Aggregation = TokenClassification::Aggregation;
using Entity      = TokenClassification::Entity;

// One token, or some that have become one
struct Piece {
    std::vector<int64_t> ids;
    std::vector<float>   scores; // of all labels
    size_t               label = 0;
    float                score = 0;
    size_t               start = 0, end = 0;
    bool                 continues = false; // the word of the piece before

    void decide(const std::vector<float> & by) {
        label = static_cast<size_t>(std::max_element(by.begin(), by.end()) - by.begin());
        score = by[label];
    }
};

// The words that the tokens are of, each with one label
std::vector<Piece> join_words(const std::vector<Piece> & tokens, Aggregation how) {
    std::vector<Piece> words;
    for (size_t from = 0, to; from < tokens.size(); from = to) {
        for (to = from + 1; to < tokens.size() && tokens[to].continues; ++to) {}
        Piece word = tokens[from];
        word.end   = tokens[to - 1].end;
        for (size_t i = from + 1; i < to; ++i) {
            word.ids.insert(word.ids.end(), tokens[i].ids.begin(), tokens[i].ids.end());
            if (how == Aggregation::max && tokens[i].score > word.score) {
                word.label = tokens[i].label;
                word.score = tokens[i].score;
            }
            for (size_t k = 0; k < word.scores.size(); ++k) word.scores[k] += tokens[i].scores[k];
        }
        if (how == Aggregation::average) {
            for (float & s : word.scores) s /= static_cast<float>(to - from);
            word.decide(word.scores);
        }
        words.push_back(std::move(word));
    }
    return words;
}

class TokenClassifier final : public Pipeline<TokenClassification> {
public:
    explicit TokenClassifier(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<TokenClassificationModel>()), labels_(context.config()) {
        // WordPiece marks tokens that continue a word, and takes punctuation as words of its own. Other tokenizers have the
        // space with the token, so that a word is what is between two spaces.
        marks_words_ = tokenizer_->token_to_id("##s") || tokenizer_->token_to_id("##e");
    }

    std::vector<Output> run_batch(const std::vector<std::string> & inputs, const Options & options) override {
        EncodeOptions encode;
        encode.offsets               = true;
        encode.overflowing           = true;
        encode.truncation.max_length = tokenizer_->max_length();
        encode.truncation.stride     = options.stride;
        std::vector<Output> out;
        for (const auto & text : inputs) {
            auto                  first = tokenizer_->encode(text, std::nullopt, encode);
            std::vector<Encoding> parts = std::move(first.overflowing);
            parts.insert(parts.begin(), std::move(first));
            Output entities;
            for (const auto & part : parts) {
                for (auto & e : find(text, part, options)) entities.push_back(std::move(e));
            }
            out.push_back(parts.size() > 1 ? without_overlaps(std::move(entities)) : std::move(entities));
        }
        return out;
    }

private:
    Output find(const std::string & text, const Encoding & encoding, const Options & options) const {
        const Tensor logits = model_->logits(make_batch(*tokenizer_, { encoding }));
        if (logits.shape().size() != 3 || logits.shape()[1] != static_cast<int64_t>(encoding.size())) throw Error("the model does not output a row of logits for each token");
        const auto count = static_cast<size_t>(logits.shape()[2]);

        std::vector<Piece> pieces;
        for (size_t i = 0; i < encoding.size(); ++i) {
            if (encoding.special_tokens_mask[i]) continue;
            Piece p;
            p.ids    = { encoding.ids[i] };
            p.start  = encoding.offsets[i].start;
            p.end    = encoding.offsets[i].end;
            p.scores = math::softmax(logits.as<float>() + i * count, count);
            p.decide(p.scores);
            const bool space = p.start == 0 || text[p.start - 1] == ' ' || text[p.start] == ' ';
            p.continues      = marks_words_ ? i > 0 && encoding.word_ids[i] == encoding.word_ids[i - 1] : !space;
            pieces.push_back(std::move(p));
        }
        const auto ignored = [&](const std::string & label) { return std::find(options.ignore_labels.begin(), options.ignore_labels.end(), label) != options.ignore_labels.end(); };
        Output     out;
        if (options.aggregation == Aggregation::none) {
            for (const auto & p : pieces) {
                if (!ignored(labels_[p.label])) out.push_back({ labels_[p.label], p.score, tokenizer_->decode(p.ids), p.start, p.end });
            }
            return out;
        }

        if (options.aggregation != Aggregation::simple) pieces = join_words(pieces, options.aggregation);
        for (size_t from = 0, to; from < pieces.size(); from = to) {
            // B- begins an entity, I- goes on with it, E- ends it, and S- is one by itself.
            auto [prefix, name]       = split(labels_[pieces[from].label]);
            std::vector<int64_t> ids  = pieces[from].ids;
            float                sum  = pieces[from].score;
            bool                 open = prefix != 'S';
            for (to = from + 1; open && to < pieces.size(); ++to) {
                const auto [next, next_name] = split(labels_[pieces[to].label]);
                if (next == 'B' || next == 'S' || next_name != name) break;
                ids.insert(ids.end(), pieces[to].ids.begin(), pieces[to].ids.end());
                sum += pieces[to].score;
                open = next != 'E';
            }
            if (!ignored(name)) out.push_back({ name, sum / static_cast<float>(to - from), trim(tokenizer_->decode(ids)), pieces[from].start, pieces[to - 1].end });
        }
        return out;
    }

    static std::pair<char, std::string> split(const std::string & label) {
        const bool prefixed = label.size() > 2 && label[1] == '-' && std::string("BIES").find(label[0]) != std::string::npos;
        return prefixed ? std::pair(label[0], label.substr(2)) : std::pair('I', label);
    }

    // Two parts of a long text can find the same entity: the longer one is right, or the one with the higher score.
    static Output without_overlaps(Output entities) {
        std::stable_sort(entities.begin(), entities.end(), [](const Entity & a, const Entity & b) { return a.start < b.start; });
        Output out;
        for (auto & e : entities) {
            if (out.empty() || e.start >= out.back().end) {
                out.push_back(std::move(e));
                continue;
            }
            const size_t length = e.end - e.start, before = out.back().end - out.back().start;
            if (length > before || (length == before && e.score > out.back().score)) out.back() = std::move(e);
        }
        return out;
    }

    std::shared_ptr<const Tokenizer>          tokenizer_;
    std::unique_ptr<TokenClassificationModel> model_;
    Labels                                    labels_;
    bool                                      marks_words_ = false;
};

} // namespace

TFCPP_REGISTER(token_classification) {
    registry.add<TokenClassification>({
        TokenClassificationModel::name,
        [](const ModelContext & c) { return c.supports<TokenClassificationModel>(); },
        [](ModelContext & c) { return std::make_unique<TokenClassifier>(c); },
    });
}

} // namespace transformers
