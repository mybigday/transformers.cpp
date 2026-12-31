#include "models/common/hotwords.h"

#include "transformers/error.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>
#include <cmath>
#include <queue>

namespace transformers {

namespace {

constexpr const char * kSpace = "\u2581"; // of SentencePiece

char32_t capital(char32_t c) {
    for (char32_t large = 0; large < 0x2000; ++large) {
        if (large != c && unicode::lowercase(large) == c) return large;
    }
    return c;
}

std::string change(const std::string & text, char32_t (*f)(char32_t), size_t letters = std::string::npos) {
    std::string out;
    unicode::for_each(text, [&](char32_t c, size_t start, size_t) { unicode::append(out, start < letters ? f(c) : c); });
    return out;
}

// Whether a language with such letters puts no spaces between its words.
bool written_together(const std::string & text) {
    const char32_t c = unicode::at(text, 0);
    return (c >= 0x0e00 && c < 0x0f00) || (c >= 0x1000 && c < 0x10a0) || (c >= 0x1780 && c < 0x1800) || (c >= 0x3040 && c < 0x3100) || (c >= 0x3400 && c < 0xa000) || (c >= 0xf900 && c < 0xfb00) ||
           (c >= 0x20000 && c < 0x40000);
}

// The state is found from the text each time, so that beams can share this.
class Preference final : public LogitsProcessor {
public:
    Preference(std::shared_ptr<const Hotwords> words, size_t prompt) : words_(std::move(words)), prompt_(prompt) {}

    bool only_looks_at_ids() const override { return true; }
    void process(const std::vector<int64_t> & ids, float * logits, size_t count) override {
        Hotwords::State state = 0;
        for (size_t i = prompt_; i < ids.size(); ++i) state = words_->next(state, ids[i]);
        words_->add(state, logits, count);
    }

private:
    std::shared_ptr<const Hotwords> words_;
    size_t                          prompt_;
};

} // namespace

Hotwords::Hotwords(const std::vector<Ids> & phrases, double score) : nodes_(1) {
    const auto each = static_cast<float>(score);
    for (const Ids & phrase : phrases) {
        State at = 0;
        for (const int64_t id : phrase) {
            const auto [it, is_new] = nodes_[at].next.emplace(id, static_cast<State>(nodes_.size()));
            at                      = it->second; // before the nodes move
            if (is_new) nodes_.emplace_back();
        }
        if (at) nodes_[at].whole = true;
    }
    std::queue<State> todo({ 0 });
    for (; !todo.empty(); todo.pop()) {
        const State from = todo.front();
        for (const auto & [id, to] : nodes_[from].next) {
            Node & node = nodes_[to];
            node.gain   = nodes_[from].open + each;
            node.open   = node.whole ? 0 : node.gain;
            if (from) node.shorter = next(nodes_[from].shorter, id);
            todo.push(to);
        }
    }
}

Hotwords::State Hotwords::next(State state, int64_t token) const {
    if (empty()) return 0;
    for (;; state = nodes_[state].shorter) {
        const auto it = nodes_[state].next.find(token);
        if (it != nodes_[state].next.end()) return it->second;
        if (state == 0) return 0;
    }
}

void Hotwords::add(State state, float * scores, size_t count, std::optional<int64_t> silent) const {
    if (empty()) return;
    const float open  = nodes_[state].open;
    const auto  valid = [&](int64_t id) { return id >= 0 && static_cast<uint64_t>(id) < count; };
    const float kept  = silent && valid(*silent) ? scores[*silent] : 0;
    std::vector<std::pair<int64_t, float>> better;
    for (State at = state;; at = nodes_[at].shorter) {
        for (const auto & [id, to] : nodes_[at].next) {
            if (valid(id) && next(state, id) == to) better.emplace_back(id, scores[id] + nodes_[to].gain - open); // else a longer phrase goes on with it
        }
        if (at == 0) break;
    }
    if (open != 0) {
        for (size_t i = 0; i < count; ++i) scores[i] -= open;
    }
    for (const auto & [id, score] : better) scores[id] = score;
    if (silent && valid(*silent)) scores[*silent] = kept;
}

Hotwords make_hotwords(const AutomaticSpeechRecognition::Options & options, const HotwordEncoder & encode) {
    if (!std::isfinite(options.hotwords_score)) throw Error("hotwords_score must be a number");
    std::vector<Hotwords::Ids> phrases;
    for (const std::string & given : options.hotwords) {
        const std::string word = trim(unicode::sanitize(given));
        if (word.empty()) continue;
        const auto add = [&](const std::string & text) {
            const size_t before = phrases.size();
            for (const bool space : { true, false }) {
                if (!space && !written_together(text)) continue;
                auto ids = encode((space ? " " : "") + text);
                if (!ids.empty()) phrases.push_back(std::move(ids));
            }
            return phrases.size() > before;
        };
        const std::string sentence = change(word, capital, 1);
        const bool        known    = add(word);
        if ((sentence != word && add(sentence)) || known) continue;
        if (!add(change(word, unicode::lowercase))) add(change(word, capital));
    }
    return { phrases, options.hotwords_score };
}

Hotwords make_hotwords(const AutomaticSpeechRecognition::Options & options, const Tokenizer & tokenizer) {
    const auto unknown = tokenizer.special_token("unk_token");
    const auto none    = unknown ? tokenizer.token_to_id(*unknown) : tokenizer.token_to_id("<unk>");
    EncodeOptions plain;
    plain.add_special_tokens = false;
    return make_hotwords(options, [&](const std::string & text) {
        const bool    space = text.front() == ' ';
        Hotwords::Ids ids   = tokenizer.encode(text, std::nullopt, plain).ids;
        // Some tokenizers write a space before each text by themselves.
        const auto    bare    = space ? tokenizer.encode(text.substr(1), std::nullopt, plain).ids : ids;
        const auto    begins  = [&](const Hotwords::Ids & x) { return !x.empty() && starts_with(tokenizer.id_to_token(x[0]), kSpace); };
        if (space && begins(bare)) ids = bare;
        if (!space && begins(ids)) {
            if (tokenizer.id_to_token(ids[0]) != kSpace) return Hotwords::Ids();
            ids.erase(ids.begin());
        }
        if (none && std::find(ids.begin(), ids.end(), *none) != ids.end()) ids.clear();
        return ids;
    });
}

void add_hotwords(GenerationOptions & generation, const AutomaticSpeechRecognition::Options & options, const std::shared_ptr<const Tokenizer> & tokenizer) {
    if (options.hotwords.empty()) return;
    const auto words = std::make_shared<const Hotwords>(make_hotwords(options, *tokenizer));
    generation.logits_processors.push_back([words](const GenerationContext & c) { return std::make_shared<Preference>(words, c.prompt.size()); });
}

} // namespace transformers
