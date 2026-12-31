#pragma once

#include "transformers/generation.h"
#include "transformers/model.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/// @file
/// The parts of tasks that generate tokens, for those who implement one.
namespace transformers {

/// A decoder that has a key/value cache or other state. The inputs and outputs of the graph say what it needs, so
/// this does not depend on the model type.
class Decoder {
public:
    /// `embed` makes inputs_embeds from input_ids, for models that have a graph for that.
    Decoder(std::shared_ptr<Model> model, const nlohmann::json & config, const std::string & graph = "decoder", const std::string & embed = "embed");

    /// For models that make inputs_embeds in another way: of `ids` [sequences, tokens], the first of which has the place
    /// `first` in its sequence.
    using Embed = std::function<ValuePtr(const std::vector<int64_t> & ids, size_t sequences, size_t first, const ValueMap & context)>;
    Decoder(std::shared_ptr<Model> model, const nlohmann::json & config, const std::string & graph, Embed embed);
    ~Decoder();

    /// How many tokens a sequence can have; 0 when not known.
    size_t max_length() const { return max_length_; }
    /// With this cache. Throws when it is not of a kind that the graph works with.
    size_t max_length(const Cache & cache) const;

    /// Whether sequences of different lengths can run together, with padding on the left.
    bool   takes_padding() const { return takes_padding_; }
    size_t max_batch() const { return max_batch_; } ///< 0: any

    /// Runs the prompts, which will have up to `capacity` tokens each in the end, and returns the logits
    /// [sequences, vocabulary] of the token after each. A single prompt goes on with what the cache has of it
    /// already. The logits can be changed, and last until the next call with the cache.
    ///
    /// `context` has the inputs that stay the same for all tokens, such as encoder_hidden_states. What the cache
    /// has is only used when these are the same values. For a prompt that is not only text it can have inputs_embeds
    /// [1, tokens, size] of the prompt, whose ids then only are for logits processors, and position_ids [axes, 1, tokens].
    /// Of these, the cache is used up to where they differ.
    Tensor begin(Cache & cache, const std::vector<std::vector<int64_t>> & prompts, size_t capacity, const ValueMap & context = {}) const;

    /// Adds one token to each sequence, and returns the logits of the next.
    Tensor step(Cache & cache, const std::vector<int64_t> & ids) const;

    /// Sequence i goes on as a copy of what `sequences[i]` is now, for beam search. There can be more or less of them than
    /// before. All must be of the same prompt.
    void select(Cache & cache, const std::vector<size_t> & sequences) const;

    /// Runs `ids` at once, for other outputs of the graph, such as attentions.
    ValueMap outputs(const std::vector<int64_t> & ids, const ValueMap & context, const std::vector<std::string> & names) const;
    bool     has_output(const std::string & name) const;

private:
    struct Inputs;

    Decoder(std::shared_ptr<Model> model, const nlohmann::json & config, const std::string & graph, Embed make, Session * embed);
    size_t same_context(const Cache::State & state, const ValueMap & context, size_t length) const;
    void   bind_context(Cache::State & state, const ValueMap & context) const;
    Tensor run(Cache & cache, const std::vector<int64_t> & ids, const std::vector<int64_t> & mask) const;

    std::shared_ptr<Model>   model_;
    std::shared_ptr<Session> decode_; ///< of the graph, when it has several signatures
    std::unique_ptr<Inputs>  inputs_;
    size_t                  max_length_    = 0;
    size_t                  max_batch_     = 0;
    bool                    takes_padding_ = true;
};

struct Generated {
    std::vector<int64_t> ids; ///< without the prompt, and without the token that ended it
    FinishReason         finish = FinishReason::length;
};

/// Called for each new token. Returns why the sequence ends here, or nothing to go on.
using OnToken = std::function<std::optional<FinishReason>(size_t sequence, int64_t id)>;

/// One result for each prompt. `options` must have all defaults of the model already. A sequence does not
/// depend on the others: each one has random numbers of its own. `tokenizer` is for logits processors. `cache`
/// is for a single prompt, and `context` is that of Decoder::begin().
std::vector<Generated> generate(const Decoder & decoder, const std::vector<std::vector<int64_t>> & prompts, const GenerationOptions & options,
                                const OnToken & on_token = nullptr, std::shared_ptr<const Tokenizer> tokenizer = nullptr, Cache * cache = nullptr,
                                const ValueMap & context = {});

} // namespace transformers
