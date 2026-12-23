#pragma once

#include "models/generation/decoder_cache_file.h"
#include "transformers/decoder.h"

namespace transformers::generation {

// Something that goes from one step of a decoder to the next: an output of the graph that is an input the
// next time.
struct CacheEntry {
    enum class Kind {
        // Each step returns a longer tensor. A DynamicCache.
        growing,
        // Each step adds to the same memory, whose length is up to us.
        shared,
        // The length is part of the graph, which writes to a position in it. A StaticCache.
        fixed,
        // A StaticCache too, but the newest token is always at the end: the graph drops the oldest one, and returns
        // the whole cache. Models for NPUs do this, which cannot write to a position that changes.
        sliding,
        // What the model remembers of all tokens, such as that of convolutions or recurrent layers. It
        // cannot go back to an earlier token.
        state,
        // What the first step makes of the input of a model with an encoder, such as the keys and values of
        // cross attention. It stays the same after that.
        constant,
    };

    std::string input, output;
    Kind        kind  = Kind::state;
    DType       dtype = DType::undefined;
    float       zero  = 0;   // what stands for 0, for a cache of whole numbers
    Shape       shape;       // for one sequence without tokens
    size_t      batch = 0;   // the dimension of sequences
    size_t      axis  = 0;   // the dimension of tokens; not for a state
    bool        in_place = false, zeros = false; // the output is written to the input, which must begin with zeros
    bool        masked = true; // the attention mask says what is read, so that there can be padding on the left
};

struct CacheLayout {
    std::vector<CacheEntry> entries;
    size_t                  capacity      = 0;    // of a StaticCache; 0: any
    bool                    sliding       = false;
    bool                    takes_padding = true; // on the left
    std::vector<size_t>     lengths;              // that the graph can have now; see ValueInfo::in_place_lengths

    explicit CacheLayout(const Session & graph);

    size_t fit(size_t length) const; // the capacity for so many tokens, or the largest there is
};

} // namespace transformers::generation

namespace transformers {

// The memory of one run of a decoder, for one batch of sequences.
struct DecoderCache::State {
    using Layout = generation::CacheLayout;
    using Entry  = generation::CacheEntry;

    State(std::shared_ptr<Model> model, Session & graph, const Layout & layout, size_t batch, size_t capacity);

    void advance(size_t count); // after a run with so many more tokens

    ValueMap context; // the inputs that do not change

    // Goes back to the first `length` tokens, or to fewer when only that is possible. Returns how many; 0: it did nothing.
    size_t crop(size_t length);

    // What a model remembers in another way than by token cannot go back. keep() saves it as it is now, for crop().
    bool has_states() const;

    // After a run that did not end: goes back to `length` tokens. False when parts of that are overwritten.
    bool undo();

    void keep();

    // Sequence i becomes a copy of what `sequences[i]` was.
    void select(const std::vector<size_t> & sequences);

    bool reserve(size_t capacity);

    // What is to be saved, and the places of keep(). Throws when that is not possible.
    std::vector<CachePart> parts(std::vector<size_t> & checkpoints) const;
    // Takes over what was saved, in a state that is new.
    void restore(const DecoderCache::Saved & saved);

    const std::shared_ptr<Model> model; // that it belongs to
    Session &                    graph;
    const Layout &               layout;
    std::unique_ptr<Binding>     run, embed;

    // To run another signature of the graph with the same cache
    Binding & run_of(const std::shared_ptr<Session> & signature);

    bool on_device() const; // whether the cache is in memory of an accelerator

    size_t batch, capacity;
    size_t length = 0; // that is in use, padding included
    size_t reused = 0;

    std::vector<std::vector<int64_t>> ids, mask;     // of each sequence
    std::vector<int64_t>              counts;        // of tokens, without padding
    Tensor                            logits, floats; // reused by the steps

private:
    struct Checkpoint {
        size_t                                         length;
        std::vector<std::pair<const Entry *, ValuePtr>> states;
    };

    Shape saved_shape(const Entry & entry, size_t tokens) const;
    void bind(const Entry & entry, const ValuePtr & memory);
    void feed(const Entry & entry, ValuePtr value);

    std::map<std::string, Tensor>   memory_; // of entries in place, by input; without data when on a device
    std::map<std::string, ValuePtr> values_; // of the other entries, and the context: what the next step takes
    std::vector<Checkpoint>         checkpoints_; // by length
    std::map<std::string, ValuePtr> spare_;       // memory for select(), for entries in place
    std::map<std::string, ValuePtr> places_;      // the memory of entries in place, on any device
    std::map<std::shared_ptr<Session>, std::unique_ptr<Binding>> others_; // of run_of()
};

} // namespace transformers
