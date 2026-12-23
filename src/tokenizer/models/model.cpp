#include "tokenizer/models/model.h"

namespace transformers::tokenizer {

void Model::read_vocab(const json & config) {
    const auto & entries = config.at("vocab");
    vocab.reserve(entries.size());
    for (const auto & [token, id] : entries.items()) vocab.add(token, id.get<int64_t>());
}

int64_t Model::unknown_id(const json & config) const {
    const auto token = string_or(config, "unk_token");
    return token.empty() ? -1 : vocab.find(token);
}

bool Model::append_bytes(std::string_view word, size_t start, size_t end, std::vector<Token> & out) const {
    static const char digits[] = "0123456789ABCDEF";
    const size_t      before   = out.size();
    for (size_t i = start; i < end; ++i) {
        const auto    byte   = static_cast<uint8_t>(word[i]);
        const char    name[] = { '<', '0', 'x', digits[byte >> 4], digits[byte & 15], '>' };
        const int64_t id     = vocab.find({ name, sizeof name });
        if (id < 0) {
            out.resize(before, {});
            return false;
        }
        out.push_back({ id, i, i + 1 });
    }
    return true;
}

std::string model_type(const json & config) {
    const auto type = string_or(config, "type");
    if (!type.empty()) return type;
    return config.at("vocab").is_array() ? "Unigram" : config.contains("merges") ? "BPE" : config.contains("continuing_subword_prefix") ? "WordPiece" : "WordLevel";
}

} // namespace transformers::tokenizer
