#include "models/generation/decoder_cache.h"
#include "transformers/decoder.h"
#include "transformers/error.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>

namespace transformers {

namespace {

ValuePtr integers(DType dtype, Shape shape, const std::vector<int64_t> & values) { return make_value(to_integers(dtype, std::move(shape), values)); }

// Some tokens of a tensor, whose dimension `axis` is that of tokens
ValuePtr tokens_of(const ValuePtr & value, size_t axis, size_t first, size_t count) {
    const Tensor from  = value->to_cpu();
    Shape        shape = from.shape();
    const auto   all   = static_cast<size_t>(shape.at(axis));
    if (first == 0 && count == all) return value;
    if (first + count > all) throw Error("the embeddings of the prompt have another length than its ids");
    shape[axis]  = static_cast<int64_t>(count);
    Tensor out   = Tensor::uninitialized(from.dtype(), shape);
    size_t outer = 1;
    for (size_t d = 0; d < axis; ++d) outer *= static_cast<size_t>(shape[d]);
    const size_t token = from.bytes() / outer / all;
    for (size_t o = 0; o < outer; ++o) std::memcpy(static_cast<uint8_t *>(out.data()) + o * count * token, static_cast<const uint8_t *>(from.data()) + (o * all + first) * token, count * token);
    return make_value(std::move(out));
}

int64_t config_number(const nlohmann::json & config, std::initializer_list<const char *> keys) {
    for (const nlohmann::json * c : { &config, find_object(config, "text_config") }) {
        if (const auto number = c ? find_integer(*c, keys) : std::nullopt) return *number;
    }
    return 0;
}

} // namespace

// What the graph takes besides the cache.
struct Decoder::Inputs {
    Inputs(Session & graph, Session * embed, Embed make) : graph(graph), embed(embed), make(std::move(make)), layout(graph) {}

    Session &               graph;
    Session *               embed;
    Embed                   make; // instead of the graph
    generation::CacheLayout layout;
    const ValueInfo *       ids = nullptr, *mask = nullptr, *positions = nullptr, *cache_positions = nullptr, *branch = nullptr, *range = nullptr, *tokens = nullptr, *logits = nullptr;

    std::vector<const ValueInfo *> past_length, total_length; // the length in use, before and after the step
    std::vector<const ValueInfo *> keep;                      // how many logits to return
    std::vector<const ValueInfo *> context;                   // what the caller gives
    std::vector<std::string>       embeds;                    // what comes from `embed`: inputs_embeds, and for some models more

    int64_t first_position = 0;
    size_t  largest_step   = 0; // 0: any
    float   hidden         = -100; // in a mask of real numbers

    // Signatures that run several tokens of a prompt at once, the longest first. They return no logits.
    struct Prefill {
        std::shared_ptr<Session> graph;
        size_t                   length;
    };
    std::vector<Prefill> prefills;

    // The one for the next tokens of a prompt; null when they should run one by one. `count`: how many there are.
    const Prefill * prefill(size_t count, size_t room, bool on_device) const {
        for (const auto & p : prefills) {
            if (p.length <= count) return &p;
        }
        // Padding after the tokens is written to the cache, but later tokens take its place before it is seen. A state would keep it.
        const size_t     kWorth = on_device ? 8 : 12; // tokens; fewer are faster one by one
        const bool       states = std::any_of(layout.entries.begin(), layout.entries.end(), [](const auto & e) { return e.kind == generation::CacheEntry::Kind::state; });
        if (prefills.empty() || states || count < kWorth || prefills.back().length > room) return nullptr;
        return &prefills.back();
    }
};

namespace {

// The session for one token at a time, when a file has several signatures
std::shared_ptr<Session> decode_signature(Session & graph) {
    const auto names = graph.signatures();
    return std::find(names.begin(), names.end(), "decode") != names.end() ? graph.signature("decode") : nullptr;
}

} // namespace

Decoder::Decoder(std::shared_ptr<Model> model, const nlohmann::json & config, const std::string & graph, const std::string & embed)
    : Decoder(model, config, graph, Embed(), model->has(embed) ? &model->session(embed) : nullptr) {}

Decoder::Decoder(std::shared_ptr<Model> model, const nlohmann::json & config, const std::string & graph, Embed embed)
    : Decoder(std::move(model), config, graph, std::move(embed), nullptr) {}

Decoder::Decoder(std::shared_ptr<Model> model, const nlohmann::json & config, const std::string & graph, Embed make, Session * embed)
    : model_(std::move(model)) {
    decode_           = decode_signature(model_->session(graph));
    Session & session = decode_ ? *decode_ : model_->session(graph);
    const bool embeds = embed || make;
    inputs_           = std::make_unique<Inputs>(session, embed, std::move(make));
    Inputs & s  = *inputs_;
    max_length_ = static_cast<size_t>(std::max<int64_t>(0, config_number(config, { "max_position_embeddings", "n_positions", "n_ctx", "max_seq_len", "max_target_positions" })));
    if (const size_t most = s.layout.lengths.empty() ? s.layout.capacity : s.layout.lengths.back()) max_length_ = max_length_ ? std::min(max_length_, most) : most;

    const auto cached = [&](const std::string & name) {
        return std::any_of(s.layout.entries.begin(), s.layout.entries.end(), [&](const auto & e) { return e.input == name; });
    };
    const bool        litert  = std::any_of(session.inputs().begin(), session.inputs().end(), [](const auto & in) { return in.name == "embeddings"; });
    const std::string by_name = litert ? "embeddings" : "inputs_embeds";
    const std::map<std::string, const ValueInfo **> single{
        { embeds ? by_name : "input_ids", &s.ids }, { "attention_mask", &s.mask }, { "position_ids", &s.positions }, { "cache_position", &s.cache_positions }, { "use_cache_branch", &s.branch },
        { "tokens", &s.ids }, { "mask", &s.mask }, { "input_pos", &s.positions }, { "param_tensor", &s.range }, { "input_tokens", &s.tokens }, // LiteRT
    };
    const std::map<std::string, std::vector<const ValueInfo *> *> numbers{
        { "num_logits_to_keep", &s.keep }, { "logits_to_keep", &s.keep }, { "past_sequence_length", &s.past_length }, { "cache_write_indices", &s.past_length }, { "write_indices", &s.past_length },
        { "total_sequence_length", &s.total_length },
    };
    if (embeds) s.embeds.push_back(by_name);
    for (const auto & in : session.inputs()) {
        if (embed && in.name != by_name && std::any_of(embed->outputs().begin(), embed->outputs().end(), [&](const auto & o) { return o.name == in.name; })) {
            s.embeds.push_back(in.name);
        } else if (const auto it = single.find(in.name); it != single.end()) {
            *it->second = &in;
        } else if (const auto n = numbers.find(in.name); n != numbers.end()) {
            n->second->push_back(&in);
        } else if (!cached(in.name) && (starts_with(in.name, "encoder_") || in.name.find("cross") != std::string::npos)) {
            s.context.push_back(&in);
        } else if (!cached(in.name)) {
            throw Error("the decoder needs the input '" + in.name + "', which text generation does not have");
        }
    }
    for (const auto & o : session.outputs()) {
        if (o.name == "logits") s.logits = &o;
    }
    if (!s.ids) throw Error(std::string("the decoder has no input '") + (embeds ? by_name : "input_ids") + "'");
    if (s.layout.entries.empty()) throw Error("the decoder has no key/value cache");
    if (!s.logits) throw Error("the decoder returns no logits");
    if (s.mask && s.mask->shape.size() != 2 && !(s.mask->shape.size() == 4 && s.mask->shape[1] == 1)) throw Error("the decoder needs an attention mask of " + std::to_string(s.mask->shape.size()) + " dimensions, which is not supported");

    takes_padding_ = s.layout.takes_padding && s.mask && s.positions; // else positions would count the padding
    if (!s.ids->shape.empty() && s.ids->shape[0] > 0) max_batch_ = static_cast<size_t>(s.ids->shape[0]);
    if (s.ids->shape.size() > 1 && s.ids->shape[1] > 0) s.largest_step = static_cast<size_t>(s.ids->shape[1]);
    // As transformers.js does it: these models count from 1.
    const std::string type = config.value("model_type", "");
    if (type == "paligemma" || type == "gemma3_text" || type == "gemma3") s.first_position = 1;
    if (!decode_) return;
    s.first_position = 0;
    if (s.mask && s.mask->name == "mask" && !s.mask->quantization) s.hidden = -1e4f;
    for (const auto & name : session.signatures()) {
        if (!starts_with(name, "prefill")) continue;
        auto         prefill = session.signature(name);
        const auto & inputs  = prefill->inputs();
        const auto   ids     = std::find_if(inputs.begin(), inputs.end(), [&](const auto & in) { return in.name == s.ids->name; });
        // Others are for images, or take part of what they need from elsewhere.
        const bool same = inputs.size() == session.inputs().size() && std::all_of(inputs.begin(), inputs.end(), [&](const auto & in) {
            return std::any_of(session.inputs().begin(), session.inputs().end(), [&](const auto & i) { return i.name == in.name && i.dtype == in.dtype; });
        });
        if (!same || ids == inputs.end() || ids->shape.size() < 2 || ids->shape[1] < 2) continue;
        s.prefills.push_back({ std::move(prefill), static_cast<size_t>(ids->shape[1]) });
    }
    std::sort(s.prefills.begin(), s.prefills.end(), [](const auto & a, const auto & b) { return a.length > b.length; });
}

Decoder::~Decoder() = default;

size_t Decoder::max_length(const Cache & cache) const {
    const size_t limit = cache.limit(inputs_->layout);
    return limit && max_length_ ? std::min(limit, max_length_) : std::max(limit, max_length_);
}

Tensor Decoder::begin(Cache & cache, const std::vector<std::vector<int64_t>> & prompts, size_t capacity, const ValueMap & context) const {
    const size_t batch = prompts.size();
    if (batch == 0 || (max_batch_ && batch > max_batch_)) throw Error("the decoder takes " + std::to_string(max_batch_) + " sequences at a time");
    size_t longest = 0;
    for (const auto & p : prompts) {
        if (p.empty()) throw Error("a prompt has no tokens");
        if (longest && p.size() != longest && !takes_padding_) throw Error("the decoder takes only sequences of the same length together");
        longest = std::max(longest, p.size());
    }
    const size_t limit = cache.limit(inputs_->layout);
    if (limit && longest > limit) throw Error("a prompt has " + std::to_string(longest) + " tokens, but the cache has room for only " + std::to_string(limit));
    // One that can grow in the middle does so when it has to, as a long one is slower.
    capacity = limit ? limit : inputs_->layout.lengths.empty() ? std::max(capacity, longest) : longest;

    // What the cache has of the prompt. The last token always runs, for its logits.
    size_t known = 0, common = 0;
    auto & state = cache.state_;
    if (cache.saved_) {
        if (cache.saved_->model != model_->identity()) throw Error("cannot load the cache: it was saved with another model, or another dtype of it");
        if (limit && cache.saved_->ids.size() > limit) throw Error("cannot load the cache: it has " + std::to_string(cache.saved_->ids.size()) + " tokens, and there is room for only " + std::to_string(limit));
        auto restored = std::make_unique<Cache::State>(model_, inputs_->graph, inputs_->layout, 1, std::max(capacity, cache.saved_->ids.size()));
        restored->restore(*cache.saved_);
        state = std::move(restored);
        cache.saved_.reset();
    }
    const size_t same = state && batch == 1 && state->batch == 1 && state->model == model_ ? same_context(*state, context, longest) : 0;
    if (same) {
        // Twice the room when there is not enough, so that a chat of many turns is not copied, or on a device
        // computed, again each time.
        if (capacity > state->capacity) {
            capacity = std::max(capacity, state->capacity * 2);
            if (max_length_) capacity = std::max(longest, std::min(capacity, max_length_));
        }
        const auto & had = state->ids[0];
        while (known < std::min(had.size(), same) && known + 1 < longest && had[known] == prompts[0][known]) ++known;
        common = known;
        if (inputs_->branch && longest - known > 8) known = 0; // one by one would take longer than all at once
        if (known) known = state->crop(known);
        if (known && !state->reserve(capacity)) known = 0;
    }
    if (known) {
        state->context = context;
    } else {
        state.reset(); // frees the memory before there is more
        state = std::make_unique<Cache::State>(model_, inputs_->graph, inputs_->layout, batch, capacity);
        bind_context(*state, context);
    }
    state->reused = known;

    // A model with states can only go back to where they were saved. That is where this prompt left the last one, as the next one
    // may do too, and shortly before the end: a chat template often writes the beginning of an answer in another way later.
    if (cache.reuse_ && batch == 1 && state->has_states() && !inputs_->branch && !inputs_->largest_step) {
        constexpr size_t kWorth = 64, kEnd = 16;
        std::vector<size_t> stops{ common };
        if (longest > kEnd) stops.push_back(longest - kEnd);
        std::sort(stops.begin(), stops.end());
        for (const size_t stop : stops) {
            if (stop < known + kWorth) continue;
            const auto from = prompts[0].begin();
            run(cache, { from + static_cast<std::ptrdiff_t>(known), from + static_cast<std::ptrdiff_t>(stop) }, std::vector<int64_t>(stop - known, 1));
            state->keep();
            known = stop;
        }
    }

    std::vector<int64_t> ids, mask;
    for (const auto & p : prompts) {
        const size_t padding = longest - p.size();
        ids.insert(ids.end(), padding, 0);
        ids.insert(ids.end(), p.begin() + static_cast<std::ptrdiff_t>(known), p.end());
        mask.insert(mask.end(), padding, 0);
        mask.insert(mask.end(), p.size() - known, 1);
    }
    return run(cache, ids, mask);
}

// How many tokens of the cache a prompt of `length` tokens can go on with, as far as the context has to do with that. The
// embeddings of a prompt that begins as the last one did are the same up to some place, and other inputs must be the same.
size_t Decoder::same_context(const Cache::State & state, const ValueMap & context, size_t length) const {
    const Inputs &   in = *inputs_;
    const ValueMap & had = state.context;
    if (had == context) return length;
    const auto by_token = [&](const std::string & name) { return name == "position_ids" || std::find(in.embeds.begin(), in.embeds.end(), name) != in.embeds.end(); };
    for (const auto * one : { &had, &context }) {
        const auto & other = one == &had ? context : had;
        for (const auto & value : *one) {
            const auto it = other.find(value.first);
            if (!by_token(value.first) && (it == other.end() || it->second != value.second)) return 0;
        }
    }
    // Only the embeddings say what an image token was, so both prompts must have them or neither.
    const auto tokens = [](const ValueMap & values) {
        const auto it = values.find("inputs_embeds");
        return it == values.end() ? size_t(0) : static_cast<size_t>(it->second->shape().at(1));
    };
    const size_t before = tokens(had), now = tokens(context);
    if (!before != !now) return 0;
    for (const auto & name : in.embeds) {
        const auto a = had.find(name), b = context.find(name);
        if (a == had.end() || b == context.end()) continue;
        const Tensor x = a->second->to_cpu(), y = b->second->to_cpu();
        if (before == 0 || now == 0) return 0;
        const size_t n = std::min(before, now), row = x.bytes() / before;
        if (x.dtype() != y.dtype() || row != y.bytes() / now) return 0;
        size_t good = 0;
        while (good < n && std::memcmp(static_cast<const uint8_t *>(x.data()) + good * row, static_cast<const uint8_t *>(y.data()) + good * row, row) == 0) ++good;
        if (good < n) length = std::min(length, good);
    }
    if (in.positions && (had.count("position_ids") || context.count("position_ids"))) {
        // As run() makes them
        const auto places = [&](const ValueMap & values) {
            const auto it = values.find("position_ids");
            return it != values.end() ? it->second->to_cpu() : Tensor(DType::i64, { 1, 1, 0 });
        };
        const Tensor x = places(had), y = places(context);
        const auto   at = [&](const Tensor & given, size_t axis, size_t token) {
            const auto n = static_cast<size_t>(given.shape().back()), axes = n ? given.count() / n : 1;
            if (token < n) return given.as<int64_t>()[std::min(axis, axes - 1) * n + token];
            const int64_t next = n ? *std::max_element(given.as<int64_t>(), given.as<int64_t>() + given.count()) + 1 : in.first_position;
            return next + static_cast<int64_t>(token - n);
        };
        const size_t axes = static_cast<size_t>(std::max(x.shape()[0], y.shape()[0])), most = std::min(length, static_cast<size_t>(std::max(x.shape().back(), y.shape().back())) + 1);
        for (size_t token = 0; token < most; ++token) {
            for (size_t axis = 0; axis < axes; ++axis) {
                if (at(x, axis, token) != at(y, axis, token)) return token;
            }
        }
    }
    return length;
}

void Decoder::bind_context(Cache::State & state, const ValueMap & context) const {
    for (const ValueInfo * in : inputs_->context) {
        const auto it = context.find(in->name);
        if (it == context.end()) throw Error("the decoder needs the input '" + in->name + "', which text generation does not have");
        state.run->input(in->name, it->second);
    }
    state.context = context;
}

void Decoder::select(Cache & cache, const std::vector<size_t> & sequences) const {
    if (!cache.state_ || sequences.empty()) throw Error("Decoder::select() needs a cache that begin() has filled");
    if (max_batch_ && sequences.size() > max_batch_) throw Error("the decoder takes only " + std::to_string(max_batch_) + " sequences at a time, so it cannot do beam search with " + std::to_string(sequences.size()));
    cache.state_->select(sequences);
}

ValueMap Decoder::outputs(const std::vector<int64_t> & ids, const ValueMap & context, const std::vector<std::string> & names) const {
    AutoCache cache(false);
    cache.state_ = std::make_unique<Cache::State>(model_, inputs_->graph, inputs_->layout, 1, ids.size());
    bind_context(*cache.state_, context);
    for (const auto & name : names) cache.state_->run->output(name, Place::cpu);
    run(cache, ids, std::vector<int64_t>(ids.size(), 1));
    ValueMap out;
    for (const auto & name : names) out[name] = cache.state_->run->value(name);
    return out;
}

bool Decoder::has_output(const std::string & name) const {
    const auto & outputs = inputs_->graph.outputs();
    return std::any_of(outputs.begin(), outputs.end(), [&](const auto & o) { return o.name == name; });
}

Tensor Decoder::step(Cache & cache, const std::vector<int64_t> & ids) const {
    if (!cache.state_ || ids.size() != cache.state_->batch) throw Error("Decoder::step() needs a cache that begin() has filled, and one token for each sequence");
    return run(cache, ids, std::vector<int64_t>(ids.size(), 1));
}

Tensor Decoder::run(Cache & cache, const std::vector<int64_t> & all_ids, const std::vector<int64_t> & all_mask) const {
    const Inputs &        in = *inputs_;
    Cache::State & s  = *cache.state_;
    const size_t          total = all_ids.size() / s.batch;
    // A graph with two branches was exported with one token after those of the cache, and is wrong for more.
    // A long prompt runs in parts: what the layers pass on stays in the cache of the processor, and takes less memory.
    constexpr size_t      kPart = 512;
    // GroupQueryAttention takes several tokens after others only for one sequence.
    const bool            whole = in.branch || s.batch > 1 || !in.graph.same_in_parts() || std::find(all_mask.begin(), all_mask.end(), 0) != all_mask.end();
    const size_t          largest = in.branch && s.length > 0 ? 1 : in.largest_step ? in.largest_step : whole ? total : std::min(total, kPart);
    const auto            rows = static_cast<int64_t>(s.batch);
    if (in.largest_step && total % largest) throw Error("the decoder takes " + std::to_string(largest) + " tokens at a time");
    const size_t          room = in.layout.lengths.empty() || cache.limit(in.layout) ? s.capacity : in.layout.lengths.back();
    if (s.length + total > room) throw Error("the key/value cache is full");

    // The same number for each sequence, in the shape that the graph wants.
    const auto same = [&](const std::vector<const ValueInfo *> & infos, size_t value) {
        for (const ValueInfo * info : infos) {
            Shape shape = info->shape;
            for (auto & d : shape) d = d < 0 ? rows : d;
            const size_t count = element_count(shape);
            s.run->input(info->name, integers(info->dtype, std::move(shape), std::vector<int64_t>(count, static_cast<int64_t>(value))));
        }
    };

    Tensor out;
    for (size_t from = 0, most = 0; from < total; from += most) {
        // The last token always runs in the graph that returns logits.
        const auto * prefill = s.batch == 1 && from + 1 < total ? in.prefill(total - from - 1, room - s.length, s.on_device()) : nullptr;
        if (!in.layout.lengths.empty() && !s.reserve(s.length + (prefill ? prefill->length : std::min(largest, total - from)))) throw Error("the key/value cache is full");
        Binding &    run     = prefill ? s.run_of(prefill->graph) : *s.run;
        most                 = prefill ? std::min(prefill->length, total - from - 1) : std::min(largest, total - from);
        const size_t width_of_step = prefill ? prefill->length : most; // with padding
        const auto columns = static_cast<int64_t>(width_of_step);
        throw_if_stopped();
        // For a failure in the middle: the next begin() must not take this cache. After a stop it can still have what was before.
        struct Guard {
            Cache & cache;
            bool           done = false;
            ~Guard() {
                if (!done && !(current_stop().requested() && cache.state_->undo())) cache.clear();
            }
        } guard{ cache };

        std::vector<int64_t> ids, at;
        for (size_t row = 0; row < s.batch; ++row) {
            for (size_t i = from; i < from + most; ++i) {
                const int64_t id = all_ids[row * total + i], m = all_mask[row * total + i];
                ids.push_back(id);
                s.ids[row].push_back(id);
                s.mask[row].push_back(m);
                at.push_back(m ? in.first_position + s.counts[row]++ : 1);
            }
        }
        for (size_t i = most; i < width_of_step; ++i) { // padding, only for one sequence
            ids.push_back(0);
            at.push_back(at.back() + 1);
        }
        const size_t first = s.length;
        if (const auto given = s.context.find("inputs_embeds"); given != s.context.end() && !in.embeds.empty() && first < static_cast<size_t>(given->second->shape().at(1))) {
            for (const auto & name : in.embeds) {
                const auto it = s.context.find(name);
                if (it == s.context.end()) throw Error("the prompt has no '" + name + "'");
                run.input(name, tokens_of(it->second, 1, first, most));
            }
        } else if (in.make) {
            run.input(in.ids->name, in.make(ids, s.batch, first, s.context));
        } else if (in.embed) {
            if (!s.embed) {
                s.embed = in.embed->bind();
                for (const auto & name : in.embeds) s.embed->output(name, Place::device);
            }
            s.embed->input("input_ids", integers(DType::i64, { rows, columns }, ids));
            s.embed->run();
            for (const auto & name : in.embeds) run.input(name, s.embed->value(name));
        } else {
            run.input(in.ids->name, integers(in.ids->dtype, { rows, columns }, ids));
        }
        if (in.tokens) run.input(in.tokens->name, integers(in.tokens->dtype, { rows, columns }, ids));
        // A StaticCache can have a mask for all of it.
        const size_t used = s.length + most, width = in.mask && in.mask->shape.back() > 0 ? static_cast<size_t>(in.mask->shape.back()) : in.layout.lengths.empty() ? used : s.capacity;
        if (used > width) throw Error("the attention mask of the decoder is too short");
        if (in.mask && in.mask->shape.size() == 4) {
            // [sequences, 1, tokens of this step, tokens in all]: what each token sees, which are those before it. The
            // graph adds real numbers to the attention, so what is hidden has a large negative one.
            const bool           real    = in.mask->quantization || in.mask->dtype == DType::f32 || in.mask->dtype == DType::f16;
            const size_t         first   = in.layout.sliding ? width - used : 0;
            const Shape          shape{ rows, 1, columns, static_cast<int64_t>(width) };
            std::vector<float>   added(real ? element_count(shape) : 0, in.hidden);
            std::vector<int64_t> seen(real ? 0 : element_count(shape), 0);
            for (size_t b = 0; b < s.batch; ++b) {
                for (size_t q = 0; q < width_of_step; ++q) {
                    for (size_t t = 0; t <= s.length + q; ++t) {
                        const size_t place = (b * width_of_step + q) * width + first + t;
                        if (t < s.mask[b].size() && !s.mask[b][t]) continue;
                        if (real) added[place] = 0;
                        else seen[place] = 1;
                    }
                }
            }
            run.input(in.mask->name, real ? make_value(from_float(*in.mask, shape, added.data())) : integers(in.mask->dtype, shape, seen));
        } else if (in.mask) {
            std::vector<int64_t> mask;
            mask.reserve(s.batch * width);
            for (const auto & m : s.mask) {
                mask.insert(mask.end(), m.begin(), m.end());
                mask.insert(mask.end(), width - used, 0);
            }
            run.input(in.mask->name, integers(in.mask->dtype, { rows, static_cast<int64_t>(width) }, mask));
        }
        const auto given_positions = in.positions ? s.context.find("position_ids") : s.context.end();
        const auto places          = given_positions != s.context.end() ? static_cast<size_t>(given_positions->second->shape().back()) : 0;
        if (first < places) {
            run.input(in.positions->name, tokens_of(given_positions->second, given_positions->second->shape().size() - 1, first, most));
        } else if (in.positions) {
            if (places) { // goes on after the largest one of the prompt
                const Tensor given = given_positions->second->to_cpu();
                const auto   next  = *std::max_element(given.as<int64_t>(), given.as<int64_t>() + given.count()) + 1;
                for (auto & p : at) p += next - in.first_position - static_cast<int64_t>(places);
            }
            Shape shape{ rows, columns };
            if (in.positions->shape.size() == 1) {
                if (rows != 1) throw Error("the decoder takes one sequence at a time");
                shape = { columns };
            } else if (in.positions->shape.size() == 3) {
                // One for each of time, height and width, which are the same for text.
                const int64_t axes = in.positions->shape[0] > 0 ? in.positions->shape[0] : 3;
                const size_t  n    = at.size();
                at.reserve(n * static_cast<size_t>(axes));
                for (int64_t a = 1; a < axes; ++a) at.insert(at.end(), at.begin(), at.begin() + static_cast<std::ptrdiff_t>(n));
                shape.insert(shape.begin(), axes);
            }
            run.input(in.positions->name, integers(in.positions->dtype, std::move(shape), at));
        }
        if (in.cache_positions) {
            std::vector<int64_t> positions(most);
            std::iota(positions.begin(), positions.end(), static_cast<int64_t>(s.length));
            run.input(in.cache_positions->name, integers(in.cache_positions->dtype, { columns }, positions));
        }
        if (in.branch) run.input(in.branch->name, integers(in.branch->dtype, { 1 }, { s.length > 0 }));
        if (in.range) {
            // Which tokens of the cache this step writes, and up to where it reads
            std::vector<int64_t> range(element_count(in.range->shape), 0);
            if (range.size() < 3) throw Error("the decoder needs '" + in.range->name + "' in an unknown shape");
            range[0] = static_cast<int64_t>(s.length);
            range[1] = range[2] = static_cast<int64_t>(s.length + most);
            run.input(in.range->name, integers(in.range->dtype, in.range->shape, range));
        }
        same(in.past_length, s.length);
        same(in.total_length, s.length + most);
        same(in.keep, 1);
        if (prefill) {
            run.run();
            s.advance(most);
            guard.done = true;
            continue;
        }

        // Memory for the logits when their shape is known, so that they are written, or copied from the
        // device, to the same place in each step.
        const Shape & known = in.logits->shape;
        out                 = Tensor();
        Shape         shape;
        if (known.size() == 3 && known[2] > 0) {
            shape = { rows, known[1] == 1 || !in.keep.empty() ? 1 : columns, known[2] };
        } else if (known.size() == 4 && known[1] > 0) {
            shape = { rows, known[1], 1, 1 }; // graphs for NPUs have the vocabulary as the channels of an image
        }
        if (!shape.empty()) {
            if (s.logits.shape() == shape) {
                out = s.logits; // bound already
            } else {
                out = Tensor::uninitialized(in.logits->dtype, shape);
                s.run->output("logits", make_value(out));
                s.logits = shape.size() == 4 || shape[1] == 1 ? out : Tensor(); // those of a long prompt are large, so they are not kept
            }
        } else {
            s.run->output("logits", Place::cpu);
        }
        s.run->run();
        s.advance(most);
        guard.done = true;
    }
    if (!out.data()) out = s.run->value("logits")->to_cpu();

    Shape shape = out.shape();
    if (shape.size() == 4 && shape[2] == 1 && shape[3] == 1) shape = { shape[0], 1, shape[1] };
    if (shape.size() != 3 || shape[0] != rows || shape[1] < 1) throw Error("the decoder returned logits of an unknown shape");
    const auto   count = static_cast<size_t>(shape[1]), size = static_cast<size_t>(shape[2]);
    const size_t bytes = size * dtype_size(out.dtype());
    const Shape  last{ shape[0], shape[2] };
    const auto   row = [&](size_t sequence) { return static_cast<uint8_t *>(out.data()) + ((sequence + 1) * count - 1) * bytes; };
    if (out.dtype() == DType::f32 && count == 1) return Tensor(DType::f32, last, out.data(), std::make_shared<Tensor>(out));

    if (s.floats.shape() != last) s.floats = Tensor::uninitialized(DType::f32, last);
    for (size_t b = 0; b < s.batch; ++b) to_float(out.dtype(), row(b), size, in.logits->quantization, s.floats.as<float>() + b * size);
    return s.floats;
}

} // namespace transformers
