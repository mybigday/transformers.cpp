#pragma once

#include "transformers/tasks.h"
#include "transformers/tokenizer.h"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace transformers {

// Makes phrases more likely while a text is written: each of their tokens is worth `score` more. A phrase that is not
// written to its end loses that again. Like the context graph of icefall, an automaton of Aho and Corasick.
class Hotwords {
public:
    using Ids   = std::vector<int64_t>;
    using State = uint32_t; // how much of which phrase the text ends with; 0: nothing

    Hotwords() = default;
    Hotwords(const std::vector<Ids> & phrases, double score);

    bool  empty() const { return nodes_.size() < 2; }
    State next(State state, int64_t token) const;

    // Adds to the score of each token what it is worth after `state`. `silent` is not a part of the text.
    void add(State state, float * scores, size_t count, std::optional<int64_t> silent = std::nullopt) const;

    // What the text has got for a phrase that it did not write to its end.
    float unfinished(State state) const { return empty() ? 0 : nodes_[state].open; }

private:
    struct Node {
        std::map<int64_t, State> next;
        State                    shorter = 0;     // for the longest end of this text that also begins a phrase
        bool                     whole   = false; // a phrase ends here
        float                    open = 0, gain = 0; // for the tokens since the last whole phrase; and for the last token, with what it completes
    };

    std::vector<Node> nodes_;
};

// The tokens of a text that begins with a space, or not; nothing when the model cannot write it.
using HotwordEncoder = std::function<Hotwords::Ids(const std::string & text)>;

// The phrases of the options in the ways that a model may write them: as they are, also at the beginning of a sentence. A
// model with only small or only capital letters gets those.
Hotwords make_hotwords(const AutomaticSpeechRecognition::Options & options, const HotwordEncoder & encode);
Hotwords make_hotwords(const AutomaticSpeechRecognition::Options & options, const Tokenizer & tokenizer);

// Adds them to what changes the logits of a model that generates text.
void add_hotwords(GenerationOptions & generation, const AutomaticSpeechRecognition::Options & options, const std::shared_ptr<const Tokenizer> & tokenizer);

} // namespace transformers
