#include "tokenizer/registry.h"

namespace transformers::tokenizer {

namespace {

class WordLevel final : public Model {
public:
    explicit WordLevel(const json & config) {
        read_vocab(config);
        unk_ = unknown_id(config);
    }

    void tokenize(std::string_view word, std::vector<Token> & out) const override {
        int64_t id = vocab.find(word);
        if (id < 0) id = unk_;
        if (id >= 0) out.push_back({ id, 0, word.size() });
    }

private:
    int64_t unk_;
};

} // namespace

TFCPP_REGISTER(word_level) {
    registry.add_model("WordLevel", [](const json & config) -> std::unique_ptr<Model> { return std::make_unique<WordLevel>(config); });
}

} // namespace transformers::tokenizer
