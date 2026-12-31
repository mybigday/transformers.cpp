#pragma once

#include "transducer.h"

#include <string>
#include <vector>

namespace transformers {

// A transducer that hears a whole window at once, for one or a few languages. Its decoder sees the last few tokens, and
// can have an LSTM next to that. With `durations` (TDT) it also says how many frames to go on after each token.
class OfflineTransducer : public AlignedSpeechModel {
public:
    explicit OfflineTransducer(ModelContext & context);

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override;

private:
    class Search;

    size_t        language_of(const std::string & wanted) const;
    Hotwords::Ids tokens_of(const std::string & text, const std::vector<bool> & allowed) const;

    std::string                      name_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    Transducer                       graphs_;
    std::vector<std::string>         languages_; // their codes, in the order of the model
    std::string                      default_;
    size_t                   context_ = 0, most_ = 0;                 // tokens that the decoder sees, and that one frame can have
    int64_t                  blank_ = 0, shortest_ = 0, longest_ = 0; // a token, and frames of the features
    std::vector<size_t>      durations_;                              // in frames; none: a blank goes on by one
};

} // namespace transformers
