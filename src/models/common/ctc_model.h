#pragma once

#include "transformers/models.h"

#include <memory>
#include <string>

namespace transformers {

// What models with a CTC head share: a graph that has scores of all tokens, or a blank, for each moment.
class CtcModel : public AlignedSpeechModel {
public:
    explicit CtcModel(ModelContext & context);

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override;

protected:
    // `inputs` are for the graph besides the features. The first `tags` frames are not for a moment of the audio, but
    // say something about all of it; `language_of` makes a language of the most likely token of the first.
    std::unique_ptr<Stream> begin(ValueMap inputs, size_t tags = 0, std::function<std::string(int64_t)> language_of = nullptr) const;

private:
    class CtcStream;

    // Changes the features as the graph needs them.
    virtual void prepare(ValueMap &) const {}

    std::shared_ptr<Model> graphs_;
    std::string            name_;
    int64_t                blank_ = 0;
};

} // namespace transformers
