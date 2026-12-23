#pragma once

#include "transformers/backend.h"
#include "transformers/source.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace transformers {

/// A text, or two for models that compare them (rerankers, entailment).
struct TextInput {
    TextInput(std::string text, std::optional<std::string> pair = std::nullopt) : text(std::move(text)), pair(std::move(pair)) {}
    TextInput(const char * text) : text(text) {}

    std::string                text;
    std::optional<std::string> pair;
};

enum class Side { right, left };

/// Shortens the texts so that they fit, special tokens included.
struct Truncation {
    enum class Strategy { longest_first, only_first, only_second };

    size_t              max_length = 0; ///< 0: no limit
    size_t              stride     = 0; ///< how many tokens each part of Encoding::overflowing repeats
    Strategy            strategy   = Strategy::longest_first;
    std::optional<Side> side; ///< where tokens are removed; not set: what the tokenizer says
};

struct Padding {
    size_t                 length      = 0; ///< 0: as long as the longest
    size_t                 multiple_of = 0; ///< rounds the length up; 0: does not
    std::optional<Side>    side;            ///< not set: what the tokenizer says
    std::optional<int64_t> id;              ///< not set: the padding token of the tokenizer
    int64_t                type_id = 0;
};

struct EncodeOptions {
    bool       add_special_tokens = true;
    Truncation truncation;
    bool       overflowing            = false; ///< keeps what truncation removes
    bool       offsets                = false; ///< fills tokens, offsets and word_ids; slower
    bool       special_tokens_as_text = false; ///< a special token written in the text is only text
    bool       added_tokens_as_text   = false; ///< and so are all other added tokens
};

struct DecodeOptions {
    bool                skip_special_tokens = true;
    std::optional<bool> clean_up_spaces; ///< no space before punctuation; not set: what the tokenizer says
};

struct Offsets {
    size_t start = 0;
    size_t end   = 0;
    bool   operator==(const Offsets & o) const { return start == o.start && end == o.end; }
};

/// All lists have one entry for each token.
struct Encoding {
    std::vector<int64_t> ids;
    std::vector<int64_t> type_ids;       ///< for the model, to tell the two texts of a pair apart
    std::vector<int64_t> attention_mask; ///< 0: padding
    std::vector<int64_t> special_tokens_mask;
    std::vector<int32_t> sequence_ids; ///< 0: from the text, 1: from the pair, -1: neither

    /// Only with EncodeOptions::offsets.
    std::vector<std::string> tokens;
    std::vector<Offsets>     offsets;  ///< bytes of the text, of the pair, or of the word that was given
    std::vector<int32_t>     word_ids; ///< -1: none

    std::vector<Encoding> overflowing; ///< only with EncodeOptions::overflowing

    size_t size() const { return ids.size(); }

    /// From one unit to another; `sequence` is 0 for the text and 1 for the pair. These need offsets.
    std::optional<std::pair<size_t, size_t>> word_to_tokens(int32_t word, int32_t sequence = 0) const; ///< first and past the last
    std::optional<Offsets>                   word_to_offsets(int32_t word, int32_t sequence = 0) const;
    std::optional<size_t>                    offset_to_token(size_t byte, int32_t sequence = 0) const;
    std::optional<int32_t>                   offset_to_word(size_t byte, int32_t sequence = 0) const;
};

struct AddedToken {
    std::string content;
    bool        special     = false; ///< left out by decode
    bool        single_word = false; ///< not inside of a word
    bool        lstrip      = false; ///< takes the spaces before it
    bool        rstrip      = false; ///< takes the spaces after it
    bool        normalized  = true;  ///< looked for in the normalized text; special tokens usually are not
};

/// For Tokenizer::apply_chat_template. The strings are JSON, except chat_template.
struct ChatOptions {
    bool        add_generation_prompt  = false; ///< ends with what begins an answer
    bool        continue_final_message = false; ///< ends with the last message, for the model to go on with it
    std::string tools;                          ///< an array of functions that the model may call
    std::string documents;                      ///< an array
    std::string variables;                      ///< an object with what else the template takes, e.g. {"enable_thinking": false}
    std::string chat_template;                  ///< the name of one that the model has, or a template
};

/// A tokenizer.json of Hugging Face `tokenizers`. All text is UTF-8; invalid bytes become U+FFFD.
/// Calls are const and may run in parallel.
class Tokenizer {
public:
    /// The chat templates of a model by name; the usual one is "default".
    using ChatTemplates = std::map<std::string, std::string>;

    /// `config` is the tokenizer_config.json, if there is one. `chat_templates`, if any, replace those of
    /// the config.
    static std::shared_ptr<const Tokenizer> from_json(const std::string & tokenizer, const std::string & config = "", const ChatTemplates & chat_templates = {});

    virtual ~Tokenizer() = default;

    virtual Encoding encode(const std::string & text, const std::optional<std::string> & pair = std::nullopt,
                            const EncodeOptions & options = {}) const = 0;

    /// For text that is already split into words: word_ids are indices into the lists.
    virtual Encoding encode_words(const std::vector<std::string> & words, const std::optional<std::vector<std::string>> & pair = std::nullopt,
                                  const EncodeOptions & options = {}) const = 0;

    virtual std::string decode(const std::vector<int64_t> & ids, const DecodeOptions & options = {}) const = 0;

    /// The text of a chat, by the template of the model. `messages` is a JSON array, for example
    /// [{"role": "user", "content": "Hello"}]. The text has the special tokens, so encode it without
    /// add_special_tokens.
    virtual std::string apply_chat_template(const std::string & messages, const ChatOptions & options = {}) const = 0;
    virtual bool        has_chat_template() const                                                              = 0;
    virtual std::optional<std::string> chat_template(const std::string & name = "default") const               = 0;

    /// How to read an answer of the model, when it says that: see response_parser.h.
    virtual std::optional<std::string> response_template() const = 0; ///< JSON
    /// The tokens that give a chat its form: the special ones, and those that a chat template writes.
    virtual std::vector<std::string> control_tokens() const = 0;

    virtual std::optional<int64_t> token_to_id(const std::string & token) const = 0;
    virtual std::string            id_to_token(int64_t id) const                = 0; ///< empty when there is none
    virtual bool                   is_special(int64_t id) const                 = 0;

    /// What a token adds to a text that has begun already. This can be a part of a character, unlike what
    /// decode() returns. Empty for special tokens.
    virtual std::string token_bytes(int64_t id) const = 0;

    virtual std::unordered_map<std::string, int64_t> vocab(bool with_added_tokens = true) const = 0;

    /// How many special tokens encode() adds.
    virtual size_t special_token_count(bool pair = false) const = 0;

    /// The same tokenizer with more tokens. One that is in the vocabulary keeps its id; others get the
    /// next free ids, which a model knows only if its embeddings were extended.
    virtual std::shared_ptr<const Tokenizer> with_added_tokens(const std::vector<AddedToken> & tokens) const = 0;

    /// The same tokenizer for a model that takes no longer texts than this.
    virtual std::shared_ptr<const Tokenizer> with_max_length(size_t length) const = 0;

    /// From tokenizer_config.json.
    virtual size_t                     max_length() const                             = 0; ///< of the model; 0 when not known
    virtual std::optional<int64_t>     pad_token_id() const                           = 0;
    virtual Side                       padding_side() const                           = 0;
    virtual std::optional<std::string> special_token(const std::string & name) const = 0; ///< e.g. "eos_token"

    /// What tokenizer.json says. As in transformers, encode() does not apply it by itself.
    virtual const std::optional<Truncation> & file_truncation() const = 0;
    virtual const std::optional<Padding> &    file_padding() const    = 0;
};

/// Turns ids into text one by one, for output as it is generated. Characters come out when they are
/// complete. Does not clean up spaces. The tokenizer must outlive it.
class DecodeStream {
public:
    explicit DecodeStream(const Tokenizer & tokenizer, bool skip_special_tokens = true);

    std::string step(int64_t id); ///< the new text; often empty
    std::string step(const std::vector<int64_t> & ids);
    std::string finish();         ///< what is left, such as an incomplete character

private:
    std::string decode() const;

    const Tokenizer *    tokenizer_;
    DecodeOptions        options_;
    std::vector<int64_t> ids_;
    std::string          prefix_;
    size_t               prefix_index_ = 0;
};

/// Pads encodings to one length.
void pad(const Tokenizer & tokenizer, std::vector<Encoding> & encodings, const Padding & padding = {});

/// Pads encodings to one length: input_ids, attention_mask and token_type_ids, int64 [batch, length].
ValueMap make_batch(const Tokenizer & tokenizer, std::vector<Encoding> encodings, const Padding & padding = {});

/// From tokenizer.json, tokenizer_config.json, chat_template.jinja and additional_chat_templates/*.jinja
/// of a model.
/// `folder`: where its files are, for models with several tokenizers.
std::shared_ptr<const Tokenizer> load_tokenizer(const ModelSource & source, const std::string & folder = {});

/// Encodes, truncates to what the model takes, and pads. `length`: that all of them must have; 0: any.
ValueMap encode_batch(const Tokenizer & tokenizer, const std::vector<TextInput> & inputs, size_t length = 0, bool add_special_tokens = true);

} // namespace transformers
