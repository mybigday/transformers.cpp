#include "core/register.h"
#include "math/softmax.h"
#include "transformers/error.h"
#include "transformers/models.h"

#include <algorithm>

namespace transformers {

namespace {

class MaskFiller final : public Pipeline<FillMask> {
public:
    explicit MaskFiller(ModelContext & context) : tokenizer_(context.tokenizer()), model_(context.load<MaskedLanguageModel>()) {
        const auto token = tokenizer_->special_token("mask_token");
        const auto id    = token ? tokenizer_->token_to_id(*token) : std::nullopt;
        if (!id) throw Error("the tokenizer has no mask token");
        mask_ = *id;
    }

    std::vector<Output> run_batch(const std::vector<std::string> & inputs, const Options & options) override {
        std::vector<int64_t> targets;
        for (const auto & word : options.targets) {
            const auto known = tokenizer_->token_to_id(word);
            EncodeOptions plain;
            plain.add_special_tokens = false;
            const auto ids = known ? std::vector<int64_t>{ *known } : tokenizer_->encode(word, std::nullopt, plain).ids;
            if (ids.empty()) throw Error("the target '" + word + "' has no tokens");
            if (std::find(targets.begin(), targets.end(), ids[0]) == targets.end()) targets.push_back(ids[0]);
        }

        EncodeOptions encode;
        encode.truncation.max_length = tokenizer_->max_length();
        std::vector<Output> out;
        for (const auto & text : inputs) { // one by one: the scores of whole vocabularies are large
            const auto          encoding = tokenizer_->encode(text, std::nullopt, encode);
            const auto &        ids      = encoding.ids;
            std::vector<size_t> masks;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] == mask_) masks.push_back(i);
            }
            if (masks.empty()) throw Error("there is no " + tokenizer_->id_to_token(mask_) + " in the text");
            const Tensor logits = model_->logits(make_batch(*tokenizer_, { encoding }));
            if (logits.shape().size() != 3 || logits.shape()[1] != static_cast<int64_t>(ids.size())) throw Error("the model does not output a row of logits for each token");
            const auto size = static_cast<size_t>(logits.shape()[2]);

            DecodeOptions decode;
            decode.skip_special_tokens = masks.size() == 1; // else the other masks would be missing in the text
            Output result;
            for (const size_t at : masks) {
                std::vector<float> scores = math::softmax(logits.as<float>() + at * size, size);
                if (!targets.empty()) {
                    std::vector<float> some;
                    for (const int64_t id : targets) some.push_back(id < static_cast<int64_t>(size) ? scores[static_cast<size_t>(id)] : 0);
                    scores = std::move(some);
                }
                std::vector<Candidate> candidates;
                for (const size_t k : math::top_k(scores, options.top_k)) {
                    Candidate c;
                    c.id          = targets.empty() ? static_cast<int64_t>(k) : targets[k];
                    c.score       = scores[k];
                    c.token       = tokenizer_->decode({ c.id });
                    auto filled   = ids;
                    filled[at]    = c.id;
                    c.text        = tokenizer_->decode(filled, decode);
                    candidates.push_back(std::move(c));
                }
                result.push_back(std::move(candidates));
            }
            out.push_back(std::move(result));
        }
        return out;
    }

private:
    using Candidate = FillMask::Candidate;

    std::shared_ptr<const Tokenizer>     tokenizer_;
    std::unique_ptr<MaskedLanguageModel> model_;
    int64_t                              mask_ = 0;
};

} // namespace

TFCPP_REGISTER(fill_mask) {
    registry.add<FillMask>({
        MaskedLanguageModel::name,
        [](const ModelContext & c) { return c.supports<MaskedLanguageModel>(); },
        [](ModelContext & c) { return std::make_unique<MaskFiller>(c); },
    });
}

} // namespace transformers
