#include "models/generation/decoder_cache.h"

#include "models/common/encoder_feature_cache.h"
#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>
#include <cstring>
#include <numeric>

namespace transformers {

namespace {

using generation::CacheEntry;
using Kind = CacheEntry::Kind;

bool has(const std::string & text, const char * part) { return text.find(part) != std::string::npos; }

// The output for an input that is a cache: past_key_values.0.key -> present.0.key, past_conv.0 -> present_conv.0,
// k_cache_self_0_in -> k_cache_self_0_out. Null for another input.
const ValueInfo * present_of(const std::string & past, const std::vector<ValueInfo> & outputs) {
    const auto find = [&](const std::string & name) -> const ValueInfo * {
        const auto it = std::find_if(outputs.begin(), outputs.end(), [&](const ValueInfo & o) { return o.name == name; });
        return it != outputs.end() ? &*it : nullptr;
    };
    if (starts_with(past, "kv_cache_")) return find(past); // LiteRT
    if (ends_with(past, "_in")) return find(past.substr(0, past.size() - 2) + "out");
    // Lengths begin with "past" too, but have only one number for each sequence.
    if (!starts_with(past, "past") || has(past, "seq")) return nullptr;
    for (const std::string prefix : { "past_key_values", "past" }) {
        if (!starts_with(past, prefix)) continue;
        for (const char * present : { "present", "present_key_values" }) {
            if (const auto * o = find(present + past.substr(prefix.size()))) return o;
        }
    }
    throw Error("the decoder has no output that continues '" + past + "'");
}

// `window`: the length of a sliding cache; 0 when there can be none. `covered`: how many tokens a mask of 4 dimensions is for.
CacheEntry entry_of(const ValueInfo & in, const ValueInfo & out, int64_t window, int64_t covered) {
    CacheEntry e;
    e.input    = in.name;
    e.output   = out.name;
    e.dtype    = in.dtype;
    e.shape    = in.shape;
    e.in_place = out.in_place == in.name;
    e.zeros    = !out.in_place_partial;
    e.masked   = !e.in_place || e.zeros || out.in_place_masked;
    if (in.quantization != out.quantization) throw Error("the cache '" + in.name + "' has another scale as an output"); // so it cannot be fed back as it is
    if (in.quantization) e.zero = in.quantization->zero_point;

    const size_t rank = e.shape.size();
    if (rank < 2) throw Error("the cache '" + in.name + "' has an unknown shape");
    if (window > 0 && rank == 4 && std::all_of(e.shape.begin(), e.shape.end(), [](int64_t d) { return d > 0; }) && std::find(e.shape.begin(), e.shape.end(), window) != e.shape.end()) {
        e.kind = Kind::sliding;
        return e;
    }
    // Usually the first dimension is the batch. GPT-2 exports have [2, batch, heads, length, size].
    if (e.shape[0] == 2 && rank == 5) e.batch = 1;
    for (size_t d = 0; d < in.dimensions.size() && d < rank; ++d) {
        if (e.shape[d] < 0 && has(in.dimensions[d], "batch") && !has(in.dimensions[d], "seq")) e.batch = d;
    }
    bool grows = false;
    for (size_t d = 0; d < rank; ++d) {
        if (d == e.batch || e.shape[d] >= 0) continue;
        if (grows) throw Error("the cache '" + in.name + "' has more than one dimension of unknown size");
        e.shape[d] = 0;
        e.axis     = d;
        grows      = true;
    }
    if (e.shape[e.batch] < 0) e.shape[e.batch] = 1;

    // LiteRT: "kv_cache_k_0", "kv_cache_v_0" and, for what is not by token, "kv_cache_c_0" and "kv_cache_r_0". The values can be
    // transposed, so the mask says which dimension is that of tokens.
    if (starts_with(in.name, "kv_cache_")) {
        if (grows) {
            e.kind = Kind::shared;
            return e;
        }
        const bool values = has(in.name, "_v_");
        if (!values && !has(in.name, "_k_")) return e;
        // Another dimension can be of the same size.
        const size_t usual = values ? 3 : 2, other = values ? 2 : 3;
        if (rank != 4 || (e.shape[usual] != covered && e.shape[other] != covered)) throw Error("the cache '" + in.name + "' has an unknown shape");
        e.kind = Kind::fixed;
        e.axis = e.shape[usual] == covered ? usual : other;
        return e;
    }

    // Without a dimension to grow, it is a StaticCache or a state. Only the first has keys and values.
    std::string rest = in.name;
    if (has(rest, "past_key_values")) rest.erase(rest.find("past_key_values"), std::strlen("past_key_values"));
    const bool keys = e.in_place || (rank >= 4 && (has(rest, "key") || has(rest, "value")));
    if (has(rest, ".encoder.") || has(rest, "cross")) {
        e.kind     = Kind::constant;
        e.in_place = false;
    } else if (grows) {
        e.kind = e.in_place ? Kind::shared : Kind::growing;
    } else if (keys) {
        e.kind = Kind::fixed;
        e.axis = rank - 2;
    }
    return e;
}

// A tensor of zeros, or of what stands for them.
Tensor zeros_of(const CacheEntry & e, Shape shape) {
    Tensor out(e.dtype, std::move(shape));
    if (e.zero == 0) return out;
    if (dtype_size(e.dtype) == 1) {
        std::memset(out.data(), static_cast<int>(e.zero), out.bytes());
    } else if (e.dtype == DType::u16) {
        std::fill_n(out.as<uint16_t>(), out.count(), static_cast<uint16_t>(e.zero));
    } else if (e.dtype == DType::i16) {
        std::fill_n(out.as<int16_t>(), out.count(), static_cast<int16_t>(e.zero));
    } else {
        throw Error("the cache '" + e.input + "' has a zero point, but is " + dtype_name(e.dtype));
    }
    return out;
}

// Copies the first `length` tokens from one tensor to another, which can have more or less room.
void copy_tokens(const Tensor & from, Tensor & to, size_t axis, size_t length) {
    size_t rows = 1, token = dtype_size(from.dtype());
    for (size_t d = 0; d < axis; ++d) rows *= static_cast<size_t>(from.shape()[d]);
    for (size_t d = axis + 1; d < from.shape().size(); ++d) token *= static_cast<size_t>(from.shape()[d]);
    const size_t from_row = static_cast<size_t>(from.shape()[axis]) * token, to_row = static_cast<size_t>(to.shape()[axis]) * token;
    for (size_t row = 0; row < rows; ++row) {
        std::memcpy(static_cast<uint8_t *>(to.data()) + row * to_row, static_cast<const uint8_t *>(from.data()) + row * from_row, length * token);
    }
}

// Row i of `to` becomes row `rows[i]` of `from`, along dimension `axis`. When `tokens` is a dimension after it, only the
// first `length` tokens are copied.
void copy_rows(const Tensor & from, Tensor & to, size_t axis, const std::vector<size_t> & rows, size_t tokens, size_t length) {
    const Shape & shape = from.shape();
    size_t        outer = 1, inner = 1, bytes = dtype_size(from.dtype());
    for (size_t d = 0; d < axis; ++d) outer *= static_cast<size_t>(shape[d]);
    const bool   part = tokens > axis;
    for (size_t d = axis + 1; d < shape.size(); ++d) (part && d < tokens ? inner : bytes) *= static_cast<size_t>(shape[d]);
    const size_t used = part ? bytes / static_cast<size_t>(shape[tokens]) * length : bytes, row = inner * bytes, count = static_cast<size_t>(shape[axis]);
    const auto * x = static_cast<const uint8_t *>(from.data());
    auto *       y = static_cast<uint8_t *>(to.data());
    if (used == 0) return;
    for (size_t o = 0; o < outer; ++o) {
        for (size_t i = 0; i < rows.size(); ++i) {
            for (size_t k = 0; k < inner; ++k) std::memcpy(y + (o * rows.size() + i) * row + k * bytes, x + (o * count + rows[i]) * row + k * bytes, used);
        }
    }
}

Tensor select_rows(const Tensor & from, size_t axis, const std::vector<size_t> & rows) {
    Shape shape = from.shape();
    shape[axis] = static_cast<int64_t>(rows.size());
    Tensor out  = Tensor::uninitialized(from.dtype(), shape);
    if (out.count()) copy_rows(from, out, axis, rows, 0, 0);
    return out;
}

// The tensor when it is in CPU memory.
std::optional<Tensor> on_cpu(const ValuePtr & value) {
    return value->on_cpu() ? std::optional<Tensor>(value->to_cpu()) : std::nullopt;
}

} // namespace

generation::CacheLayout::CacheLayout(const Session & graph) {
    // A sliding cache has room for what the mask covers without the tokens of the step itself.
    int64_t covered = 0, step = 0;
    for (const auto & in : graph.inputs()) {
        if ((in.name == "attention_mask" || in.name == "mask") && in.shape.size() == 4) covered = in.shape[3];
        if (in.name == "input_ids" && in.shape.size() == 2) step = in.shape[1];
    }
    for (const auto & in : graph.inputs()) {
        const ValueInfo * out = present_of(in.name, graph.outputs());
        if (!out) continue;
        entries.push_back(entry_of(in, *out, step > 0 ? covered - step : 0, covered));
        const CacheEntry & e = entries.back();
        // Entries of different lengths: the shorter ones belong to layers with a sliding window.
        if (e.kind == Kind::fixed) capacity = std::max(capacity, static_cast<size_t>(e.shape[e.axis]));
        if (e.kind == Kind::sliding) {
            sliding  = true;
            capacity = static_cast<size_t>(covered);
        }
        if (e.kind == Kind::state || !e.masked) takes_padding = false;
        if (e.kind != Kind::shared || out->in_place_lengths.empty()) continue;
        if (!lengths.empty() && lengths != out->in_place_lengths) throw Error("the caches of the decoder have different lengths");
        lengths = out->in_place_lengths;
    }
}

size_t generation::CacheLayout::fit(size_t length) const {
    if (capacity) return capacity;
    if (lengths.empty()) return length;
    const auto it = std::lower_bound(lengths.begin(), lengths.end(), length);
    return it == lengths.end() ? lengths.back() : *it;
}

Cache::State::State(std::shared_ptr<Model> m, Session & g, const Layout & l, size_t b, size_t c)
    : model(std::move(m)), graph(g), layout(l), run(g.bind()), batch(b), capacity(l.fit(c)), ids(b), mask(b), counts(b) {
    for (const Entry & e : layout.entries) {
        Shape shape    = e.shape;
        if (e.kind != Kind::sliding) shape[e.batch] = static_cast<int64_t>(batch); // else all of it is known
        if (!e.in_place) {
            feed(e, make_value(zeros_of(e, shape))); // empty, or zeros
            run->output(e.output, Place::device);
            continue;
        }
        if (e.kind == Kind::shared) shape[e.axis] = static_cast<int64_t>(capacity);
        const ValuePtr memory = graph.allocate(e.input, shape);
        bind(e, memory);
        if (!e.zeros) continue;
        // The whole cache is read, and masked after that: NaN in unused memory would spread.
        if (auto tensor = on_cpu(memory); tensor && e.zero == 0) {
            std::memset(tensor->data(), 0, tensor->bytes());
        } else if (const Tensor zeros = zeros_of(e, shape); !layout.lengths.empty() && graph.edit(memory, [&](void * data) { std::memcpy(data, zeros.data(), zeros.bytes()); })) {
            // The graph has no output that would write all of it.
        } else {
            run->input(e.input, make_value(zeros)); // for the first run, which writes all of `memory`
        }
    }
}

void Cache::State::bind(const Entry & entry, const ValuePtr & memory) {
    run->input(entry.input, memory);
    run->output(entry.output, memory);
    places_[entry.input] = memory;
    others_.clear();
}

Binding & Cache::State::run_of(const std::shared_ptr<Session> & signature) {
    auto & binding = others_[signature];
    if (binding) return *binding;
    binding = signature->bind();
    for (const Entry & e : layout.entries) {
        if (!e.in_place) throw Error("the signatures of the decoder cannot share the cache '" + e.input + "'");
        binding->input(e.input, places_.at(e.input));
        binding->output(e.output, places_.at(e.input));
    }
    return *binding;
}

bool Cache::State::on_device() const {
    return std::any_of(places_.begin(), places_.end(), [](const auto & place) { return !place.second->on_cpu(); });
}

void Cache::State::advance(size_t count) {
    for (const Entry & e : layout.entries) {
        if (e.kind == Kind::constant) {
            // Later outputs can be empty, or copies.
            if (length > 0) continue;
            feed(e, run->value(e.output));
            run->drop_output(e.output);
            continue;
        }
        if (!e.in_place) feed(e, run->value(e.output));
        else if (length == 0 && e.zeros) run->input(e.input, run->value(e.output));
    }
    length += count;
}

void Cache::State::feed(const Entry & entry, ValuePtr value) {
    run->input(entry.input, value);
    values_[entry.input] = std::move(value);
}

void Cache::State::select(const std::vector<size_t> & sequences) {
    const bool same = sequences.size() == batch;
    if (same && std::is_sorted(sequences.begin(), sequences.end()) && std::adjacent_find(sequences.begin(), sequences.end()) == sequences.end()) return;
    checkpoints_.clear();
    const std::vector<int64_t> rows(sequences.begin(), sequences.end());
    const auto                 selected = [&](const ValuePtr & value, size_t axis) {
        const auto there = graph.gather(value, axis, rows);
        return there ? there : make_value(select_rows(value->to_cpu(), axis, sequences));
    };
    for (const Entry & e : layout.entries) {
        if (e.kind == Kind::constant && same) continue; // of the prompt, which is the same for all
        const ValuePtr from  = e.in_place ? places_.at(e.input) : values_.at(e.input);
        Shape          shape = from->shape();
        if (e.kind == Kind::sliding && !same) throw Error("the decoder takes one sequence at a time");
        shape[e.batch] = static_cast<int64_t>(sequences.size());
        if (!e.in_place) {
            feed(e, selected(from, e.batch));
            continue;
        }
        ValuePtr & spare = spare_[e.input];
        const bool fresh = !spare || spare->shape() != shape;
        if (fresh) spare = graph.allocate(e.input, shape);
        if (!graph.gather(from, e.batch, rows, spare)) {
            const Tensor source = from->to_cpu();
            const bool   done   = graph.edit(spare, [&](void * data) {
                Tensor to(e.dtype, shape, data, nullptr);
                // The graph reads all of it, and a NaN stays one with a weight of 0.
                if (e.zeros && fresh) std::memcpy(data, zeros_of(e, shape).data(), to.bytes());
                // What is not in use yet stays out of it, which is most of a long cache.
                copy_rows(source, to, e.batch, sequences, e.kind == Kind::shared || e.kind == Kind::fixed ? e.axis : 0, length);
            });
            if (!done) throw Error("cannot write to the key/value cache");
        }
        bind(e, spare);
        spare = same ? from : nullptr;
    }
    if (!same) {
        for (const auto & [name, value] : context) {
            const auto & inputs = graph.inputs();
            if (std::none_of(inputs.begin(), inputs.end(), [&n = name](const ValueInfo & in) { return in.name == n; })) continue;
            ValuePtr &  now   = values_.emplace(name, value).first->second;
            const Shape shape = now->shape();
            if (shape.empty() || shape[0] != static_cast<int64_t>(batch)) continue;
            now = selected(now, 0);
            run->input(name, now);
        }
    }
    const auto pick = [&](auto & list) {
        auto out = list;
        out.clear();
        for (const size_t s : sequences) out.push_back(list.at(s));
        list = std::move(out);
    };
    pick(ids);
    pick(mask);
    pick(counts);
    batch = sequences.size();
}

bool Cache::State::undo() {
    // Others get new memory in each run, which is only used after that. In place, a run adds to keys and values.
    const bool whole = std::all_of(layout.entries.begin(), layout.entries.end(), [&](const Entry & e) {
        return !e.in_place || e.kind == Kind::shared || (e.kind == Kind::fixed && static_cast<size_t>(e.shape[e.axis]) >= layout.capacity);
    });
    if (!whole || length == 0) return false;
    for (size_t b = 0; b < batch; ++b) {
        ids[b].resize(length);
        mask[b].resize(length);
        counts[b] = std::count(mask[b].begin(), mask[b].end(), 1);
    }
    return true;
}

bool Cache::State::has_states() const {
    return std::any_of(layout.entries.begin(), layout.entries.end(), [](const Entry & e) { return e.kind == Kind::state; });
}

void Cache::State::keep() {
    constexpr size_t kMost = 4;
    Checkpoint       now{ length, {} };
    for (const Entry & e : layout.entries) {
        if (e.kind != Kind::state) continue;
        if (e.in_place) return;
        now.states.emplace_back(&e, values_.at(e.input)); // each run makes new ones, so this is no copy
    }
    if (checkpoints_.size() == kMost) checkpoints_.erase(checkpoints_.begin());
    checkpoints_.push_back(std::move(now));
}

size_t Cache::State::crop(size_t to) {
    if (to > length) return 0;
    if (to == length) return to;
    const Checkpoint * back = nullptr;
    if (has_states()) {
        for (const auto & c : checkpoints_) {
            if (c.length <= to) back = &c;
        }
        if (!back) return 0;
        to = back->length;
    }
    std::vector<std::pair<const Entry *, ValuePtr>> shorter;
    for (const Entry & e : layout.entries) {
        if (e.kind == Kind::sliding) return 0;
        // A window that has moved lacks the tokens before it.
        if (e.kind == Kind::fixed && static_cast<size_t>(e.shape[e.axis]) < std::max(length, layout.capacity)) return 0;
        if (e.kind != Kind::growing) continue; // the length in use is an input of the graph, or there is none
        const ValuePtr & whole = values_.at(e.input);
        Shape            shape = whole->shape();
        if (shape[e.axis] != static_cast<int64_t>(length)) return 0;
        std::vector<int64_t> first(to);
        std::iota(first.begin(), first.end(), 0);
        ValuePtr part = graph.gather(whole, e.axis, first);
        if (!part) {
            shape[e.axis] = static_cast<int64_t>(to);
            Tensor made   = Tensor::uninitialized(e.dtype, shape);
            copy_tokens(whole->to_cpu(), made, e.axis, to);
            part = make_value(std::move(made));
        }
        shorter.emplace_back(&e, std::move(part));
    }
    for (auto & [e, part] : shorter) feed(*e, std::move(part));
    if (back) {
        for (const auto & [e, value] : back->states) feed(*e, value);
        checkpoints_.erase(checkpoints_.begin() + (back - checkpoints_.data()) + 1, checkpoints_.end());
    }
    length = to;
    for (size_t b = 0; b < batch; ++b) {
        ids[b].resize(to);
        mask[b].resize(to);
        counts[b] = std::count(mask[b].begin(), mask[b].end(), 1);
    }
    return to;
}

bool Cache::State::reserve(size_t room) {
    if (room <= capacity) return true;
    if (layout.capacity) return false;
    if (!layout.lengths.empty() && room > layout.lengths.back()) return false;
    room = layout.fit(room);
    for (const Entry & e : layout.entries) {
        if (e.kind != Kind::shared) continue;
        const Tensor from  = places_.at(e.input)->to_cpu();
        Shape        shape = from.shape();
        shape[e.axis]      = static_cast<int64_t>(room);
        const ValuePtr memory = graph.allocate(e.input, shape);
        const bool     copied = graph.edit(memory, [&](void * data) {
            Tensor to(e.dtype, shape, data, nullptr);
            if (e.zeros) std::memcpy(data, zeros_of(e, shape).data(), to.bytes());
            copy_tokens(from, to, e.axis, length);
        });
        if (!copied) throw Error("cannot write to the key/value cache");
        bind(e, memory);
    }
    capacity = room;
    return true;
}

// Of keys and values only the tokens in use are saved. A window that can have moved is saved as it is.
Shape Cache::State::saved_shape(const Entry & e, size_t tokens) const {
    Shape shape = e.shape;
    if (e.kind != Kind::sliding) shape[e.batch] = 1;
    const bool window = e.kind == Kind::fixed && static_cast<size_t>(e.shape[e.axis]) < layout.capacity;
    if (e.kind == Kind::growing || e.kind == Kind::shared || (e.kind == Kind::fixed && !window)) shape[e.axis] = static_cast<int64_t>(tokens);
    return shape;
}

std::vector<CachePart> Cache::State::parts(std::vector<size_t> & checkpoints) const {
    if (batch != 1) throw Error("only the cache of one text can be saved");
    if (!context.empty()) throw Error("the cache of a text with images, audio or an encoder cannot be saved");
    std::vector<CachePart> out;
    for (const Entry & e : layout.entries) {
        if (e.kind == Kind::constant) throw Error("the cache of a model with an encoder cannot be saved");
        const ValuePtr & value = e.in_place ? places_.at(e.input) : values_.at(e.input);
        const Shape shape = saved_shape(e, length);
        out.push_back({ e.input, e.dtype, shape, [&e, shape, value, tokens = length] {
                           const Tensor from = value->to_cpu();
                           if (from.shape() == shape) return from;
                           Tensor to = Tensor::uninitialized(e.dtype, shape);
                           copy_tokens(from, to, e.axis, tokens);
                           return to;
                       } });
    }
    for (const auto & c : checkpoints_) {
        for (const auto & [e, value] : c.states) {
            out.push_back({ "checkpoint." + std::to_string(checkpoints.size()) + "." + e->input, e->dtype, saved_shape(*e, 0), [v = value] { return v->to_cpu(); } });
        }
        checkpoints.push_back(c.length);
    }
    return out;
}

void Cache::State::restore(const Saved & saved) {
    const size_t tokens = saved.ids.size();
    if (tokens > capacity) throw Error("cannot load the cache: it has " + std::to_string(tokens) + " tokens, and the model takes only " + std::to_string(capacity));
    // Not the memory of the file, which may change later
    const auto copy = [](const Tensor & from) {
        Tensor to = Tensor::uninitialized(from.dtype(), from.shape());
        if (from.count()) std::memcpy(to.data(), from.data(), from.bytes());
        return to;
    };
    for (const Entry & e : layout.entries) {
        if (e.kind == Kind::constant) throw Error("cannot load the cache: the model has an encoder");
        const Tensor from  = saved.tensor(e.input, e.dtype, saved_shape(e, tokens));
        const Shape  shape = e.in_place ? places_.at(e.input)->shape() : e.kind == Kind::growing ? from.shape() : values_.at(e.input)->shape();
        const auto   fill  = [&](Tensor & to) {
            if (from.shape() == shape) {
                if (to.count()) std::memcpy(to.data(), from.data(), to.bytes());
                return;
            }
            if (e.zeros) std::memcpy(to.data(), zeros_of(e, shape).data(), to.bytes());
            copy_tokens(from, to, e.axis, tokens);
        };
        if (!e.in_place) {
            Tensor to = Tensor::uninitialized(e.dtype, shape);
            fill(to);
            feed(e, make_value(std::move(to)));
            continue;
        }
        const ValuePtr memory = places_.at(e.input);
        if (!graph.edit(memory, [&](void * data) {
                Tensor to(e.dtype, shape, data, nullptr);
                fill(to);
            })) throw Error("cannot load the cache: its memory is on an accelerator");
        bind(e, memory); // instead of the zeros for the first run
    }
    checkpoints_.clear();
    for (size_t i = 0; i < saved.checkpoints.size(); ++i) {
        Checkpoint at{ saved.checkpoints[i], {} };
        for (const Entry & e : layout.entries) {
            if (e.kind == Kind::state) at.states.emplace_back(&e, make_value(copy(saved.tensor("checkpoint." + std::to_string(i) + "." + e.input, e.dtype, saved_shape(e, 0)))));
        }
        checkpoints_.push_back(std::move(at));
    }
    ids[0]    = saved.ids;
    mask[0]   = std::vector<int64_t>(tokens, 1);
    counts[0] = static_cast<int64_t>(tokens);
    length    = tokens;
}

Cache::Cache(Policy policy, size_t max_length, bool reuse) : policy_(policy), max_length_(max_length), reuse_(reuse) {}
Cache::~Cache() = default;

// How many tokens the cache has room for; 0: as many as the model takes. Throws when the graph does not work with this kind.
size_t Cache::limit(const generation::CacheLayout & layout) const {
    if (policy_ == Policy::automatic) return 0;
    const auto has_kind = [&](Kind kind) { return std::any_of(layout.entries.begin(), layout.entries.end(), [&](const CacheEntry & e) { return e.kind == kind; }); };
    if (policy_ == Policy::dynamic) {
        if (layout.capacity) throw Error("the graph of this model has a cache of " + std::to_string(layout.capacity) + " tokens in it, so it needs a StaticCache or an AutoCache, not a DynamicCache");
        return 0;
    }
    if (!layout.capacity && (has_kind(Kind::growing) || !has_kind(Kind::shared))) throw Error("the graph of this model makes a new cache in each step, so it needs a DynamicCache or an AutoCache, not a StaticCache");
    const size_t most = layout.capacity ? layout.capacity : layout.lengths.empty() ? 0 : layout.lengths.back();
    if (!layout.capacity && !max_length_) throw Error("a StaticCache needs max_cache_len for this model, whose graph takes any length");
    if (most && max_length_ > most) throw Error("max_cache_len is " + std::to_string(max_length_) + ", but the model takes only " + std::to_string(most));
    return max_length_ ? max_length_ : most;
}

const char * Cache::implementation() const {
    const bool fixed = policy_ == Policy::fixed || (policy_ == Policy::automatic && state_ && state_->layout.capacity);
    return fixed ? "static" : policy_ == Policy::dynamic || state_ ? "dynamic" : "auto";
}

void   Cache::clear() {
    state_.reset();
    features_.reset();
    saved_.reset();
}
Cache::Features & Cache::features() {
    if (!features_) features_ = std::make_unique<Features>();
    return *features_;
}
size_t Cache::length() const { return state_ ? state_->length : saved_ ? saved_->ids.size() : 0; }
size_t Cache::reused() const { return state_ ? state_->reused : 0; }

} // namespace transformers
