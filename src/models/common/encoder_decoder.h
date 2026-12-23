#pragma once

#include "transformers/models.h"

namespace transformers {

// The two graphs of a model whose decoder looks at what the encoder has made of the input, and the generation options that
// come with them. For any kind of input.
class EncoderDecoder {
public:
    static bool matches(const ModelContext & context) { return context.has_graph("encoder_model") && context.has_graph("decoder_model_merged"); }

    // `more`: other graphs by name. With an "embed" the decoder gets its embeddings from that.
    explicit EncoderDecoder(ModelContext & context, std::map<std::string, std::string> more = {});

    ValueMap                  encode(const ValueMap & inputs) const; // the context for the decoder
    const Model &             graphs() const { return *graphs_; }
    const Decoder &           decoder() const { return decoder_; }
    const GenerationOptions & defaults() const { return defaults_; }
    int64_t                   start() const { return start_; }

private:
    static std::shared_ptr<Model> load(ModelContext & context, std::map<std::string, std::string> graphs);

    std::shared_ptr<Model> graphs_;
    Decoder                decoder_;
    GenerationOptions      defaults_;
    int64_t                start_ = 0;
};

} // namespace transformers
