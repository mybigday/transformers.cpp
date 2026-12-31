#pragma once

#include "nlohmann/json.hpp"
#include "transformers/source.h"
#include "transformers/stop.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/// @file
/// How tasks that generate tokens choose them.
namespace transformers {

class Tokenizer;
namespace generation {
struct CacheLayout;
}

/// Changes the logits of the next token, for one sequence. To rule a token out, set it to -infinity.
class LogitsProcessor {
public:
    virtual ~LogitsProcessor() = default;

    /// `ids` are the prompt and what has been generated so far.
    virtual void process(const std::vector<int64_t> & ids, float * logits, size_t count) = 0;

    /// Whether the same `ids` always lead to the same changes, whatever came before. Only then it works with num_beams.
    virtual bool only_looks_at_ids() const { return false; }
};

struct GenerationContext {
    std::vector<int64_t>             prompt;
    std::vector<int64_t>             eos_token_id; ///< any of these ends the text
    std::shared_ptr<const Tokenizer> tokenizer;    ///< can be null, when generate() is used without one
};

/// Makes the processor of a sequence, which may keep state, before its first token.
using LogitsProcessorFactory = std::function<std::shared_ptr<LogitsProcessor>(const GenerationContext &)>;

/// The names and meanings are those of GenerationConfig in transformers. What is not set comes from
/// generation_config.json of the model, and then from the defaults that are given here.
struct GenerationOptions {
    /// @name How long
    /// @{
    std::optional<size_t> max_new_tokens; ///< 256, unless there is a max_length
    std::optional<size_t> max_length;     ///< prompt included
    std::optional<size_t> min_new_tokens; ///< 0
    std::optional<size_t> min_length;     ///< 0; prompt included
    /// @}

    /// @name Beam search
    /// Goes on with the most likely texts so far, and takes the best one in the end. It cannot be combined
    /// with do_sample or with logits_processors that keep state, such as a grammar, and shows no text before it is done.
    /// @{
    enum class EarlyStopping {
        no,    ///< ends when no better text is likely
        yes,   ///< ends when there are num_beams complete texts
        never, ///< ends when no better text is possible
    };
    std::optional<size_t>        num_beams;          ///< 1: none
    std::optional<double>        length_penalty;     ///< 1; more prefers longer texts, and less than 0 shorter ones
    std::optional<EarlyStopping> early_stopping;     ///< no
    std::optional<bool>          renormalize_logits; ///< false; after the changes below
    /// @}

    /// @name Which token
    /// The most likely one, or a random one of those that all of these leave.
    /// @{
    std::optional<bool>     do_sample;      ///< false
    std::optional<double>   temperature;    ///< 1
    std::optional<size_t>   top_k;          ///< 50; 0: all
    std::optional<double>   top_p;          ///< 1: all
    std::optional<double>   min_p;          ///< 0: all
    std::optional<double>   typical_p;      ///< 1: all
    std::optional<double>   epsilon_cutoff; ///< 0: all
    std::optional<double>   eta_cutoff;     ///< 0: all
    std::optional<uint64_t> seed;           ///< not set: a different one each time
    /// @}

    /// @name Changes of the logits, in this order
    /// @{
    using Sequence = std::vector<int64_t>;
    std::optional<std::vector<std::pair<Sequence, double>>> sequence_bias;
    std::optional<double>                                   repetition_penalty;   ///< 1: none
    std::optional<size_t>                                   no_repeat_ngram_size; ///< 0: none
    std::optional<std::vector<Sequence>>                    bad_words_ids;
    std::optional<int64_t>                                  forced_bos_token_id;
    std::optional<std::vector<int64_t>>                     forced_eos_token_id;
    std::optional<std::pair<size_t, double>>                exponential_decay_length_penalty; ///< from which new token on, and the factor
    std::optional<std::vector<int64_t>>                     suppress_tokens;
    std::optional<std::vector<int64_t>>                     begin_suppress_tokens;
    std::vector<LogitsProcessorFactory>                     logits_processors; ///< for example a grammar; see grammar.h
    /// @}

    std::optional<std::vector<int64_t>> eos_token_id; ///< any of these ends the text
    StopToken                           stop;         ///< ends the run early (stop.h)

    static GenerationOptions from_json(const nlohmann::json & generation_config);

    /// These options, and `defaults` for what is not set.
    GenerationOptions with_defaults(const GenerationOptions & defaults) const;
};

/// What a model has computed for a text, so that a longer text with the same beginning need not start again: the
/// next turn of a chat, for example. Give the same one to each call. It takes memory for as long as it exists, and
/// must not be used by two calls at the same time. Like `past_key_values` of transformers.
///
/// The kinds are the classes below. The graph of a model decides which ones work, and a call throws when the kind is another one.
class Cache {
public:
    virtual ~Cache();
    Cache(const Cache &)             = delete;
    Cache & operator=(const Cache &) = delete;

    size_t length() const; ///< in tokens
    size_t reused() const; ///< how many tokens of the last prompt it had already
    void   clear();        ///< frees the memory

    /// "dynamic" or "static"; "auto" for an AutoCache before its first use
    const char * implementation() const;

    /// Writes what was computed to a file, for a later run of the program: of a long text that many prompts begin with, for
    /// example. For the cache of one text without images or audio, in memory of the CPU. The text can be read from the file.
    void        save(const std::filesystem::path & path) const;
    std::string bytes() const; ///< the same file in memory

    // For implementations of models
    struct State;
    struct Features;
    struct Saved;
    Features & features(); ///< of the images and audio in the prompt

protected:
    enum class Policy { automatic, dynamic, fixed };
    Cache(Policy policy, size_t max_length, bool reuse = true);
    void open(BlobPtr file); ///< takes over what was saved, at the first use

private:
    friend class Decoder;
    void   write(const std::function<void(size_t size)> & begin, const std::function<void(const void * data, size_t size)> & add) const;
    size_t limit(const generation::CacheLayout & layout) const;

    Policy                    policy_;
    size_t                    max_length_; ///< 0: not set
    bool                      reuse_;
    std::unique_ptr<State>    state_;
    std::unique_ptr<Features> features_;
    std::unique_ptr<Saved>    saved_; ///< until the first use
};

/// The kind that fits the graph of the model. It works with every model.
///
/// load() is for a file of save(), of any kind. The next call that has the cache throws when that is not with the same model in the
/// same dtype. The file must not be modified until then.
class AutoCache final : public Cache {
public:
    explicit AutoCache(bool reuse = true) : Cache(Policy::automatic, 0, reuse) {} ///< false: for one text only, so that nothing is done for the next
    static std::shared_ptr<AutoCache> load(const std::filesystem::path & path);
    static std::shared_ptr<AutoCache> load(BlobPtr file);
};

/// Grows with the text. Not for graphs that have the length in them.
class DynamicCache final : public Cache {
public:
    DynamicCache() : Cache(Policy::dynamic, 0) {}
    static std::shared_ptr<DynamicCache> load(const std::filesystem::path & path);
    static std::shared_ptr<DynamicCache> load(BlobPtr file);
};

/// Has all its memory from the start, and ends the text when that is full. For graphs that have the length in them, such as those for
/// NPUs, and for those that write to memory of any length, as GroupQueryAttention does.
class StaticCache final : public Cache {
public:
    /// In tokens. Graphs that have the length in them do not need it; with less, a text ends earlier.
    explicit StaticCache(size_t max_cache_len = 0) : Cache(Policy::fixed, max_cache_len) {}
    static std::shared_ptr<StaticCache> load(const std::filesystem::path & path, size_t max_cache_len = 0);
    static std::shared_ptr<StaticCache> load(BlobPtr file, size_t max_cache_len = 0);
};

enum class FinishReason {
    stop,   ///< the model ended the text, or a stop string did
    length, ///< no more tokens are allowed, or the model takes no more
    cancelled,
};

} // namespace transformers
