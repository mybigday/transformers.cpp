#pragma once

#include "transformers/models.h"

namespace transformers {

// A language model with encoders for images or audio, whose features take the place of tokens in the prompt. The graphs
// say what they need, so this is for most of them.
class MultimodalModel : public MultimodalLanguageModel {
public:
    static bool matches(const ModelContext & context);

    explicit MultimodalModel(ModelContext & context);

    Prompt                    encode(const ValueMap & inputs, DecoderCache * cache = nullptr) const override;
    const Decoder &           decoder() const override { return decoder_; }
    const GenerationOptions & defaults() const override { return defaults_; }

protected:
    // position_ids of a prompt with images; null when each token has the next one
    virtual ValuePtr positions(const std::vector<int64_t> & /*ids*/, const ValueMap & /*inputs*/) const { return nullptr; }

    int64_t image_token() const { return image_token_; }

private:
    static std::shared_ptr<Model> load(ModelContext & context);

    std::shared_ptr<Model> graphs_;
    Decoder                decoder_;
    GenerationOptions      defaults_;
    int64_t                image_token_ = -1, audio_token_ = -1;
};

// The options of generation_config.json, with an end token that only config.json has
GenerationOptions generation_defaults(const ModelContext & context);

// Runs a graph with those of `inputs` that it has, in the type that it wants.
ValueMap run_encoder(const Model & model, const std::string & graph, const ValueMap & inputs);

// The rows of the first output, or the one with this name: [features, size]
Tensor features_of(const ValueMap & outputs, const char * name);

// Token ids of a processor
std::vector<int64_t> ids_of(const ValueMap & inputs);

} // namespace transformers
