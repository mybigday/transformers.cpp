#include "tokenizer/registry.h"

#include <algorithm>

namespace transformers::tokenizer {

namespace {

class WordPiece final : public Model {
public:
    explicit WordPiece(const json & config) {
        read_vocab(config);
        unk_    = unknown_id(config);
        prefix_ = config.value("continuing_subword_prefix", "##");
        limit_  = config.value("max_input_chars_per_word", size_t(100));
        if (unk_ < 0) throw Error("the WordPiece tokenizer has no unknown token");
    }

    void tokenize(std::string_view word, std::vector<Token> & out) const override {
        const size_t before  = out.size();
        const auto   unknown = [&] {
            out.resize(before, {});
            out.push_back({ unk_, 0, word.size() });
        };
        if (word.size() > limit_ && word.size() - static_cast<size_t>(std::count_if(word.begin(), word.end(), unicode::is_continuation)) > limit_) return unknown();
        std::string part;
        for (size_t start = 0; start < word.size();) {
            const size_t skip = start > 0 ? prefix_.size() : 0;
            part.assign(prefix_, 0, skip);
            part += word.substr(start, vocab.longest());
            // A cut inside a character is never in the vocabulary.
            int64_t id = -1;
            while (part.size() > skip && (id = vocab.find(part)) < 0) part.pop_back();
            if (id < 0) return unknown();
            out.push_back({ id, start, start + part.size() - skip });
            start += part.size() - skip;
        }
    }

private:
    std::string prefix_;
    int64_t     unk_;
    size_t      limit_;
};

} // namespace

TFCPP_REGISTER(word_piece) {
    registry.add_model("WordPiece", [](const json & config) -> std::unique_ptr<Model> { return std::make_unique<WordPiece>(config); });
}

} // namespace transformers::tokenizer
