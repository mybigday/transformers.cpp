#include "models/common/litertlm_npu_decoder.h"

#include "transformers/error.h"
#include "utils/string.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace transformers {

namespace {

constexpr char kCache[] = "kv_cache_", kSlice[] = "kv_slice_", kLength[] = "_cache_";

std::string slice_of(const std::string & cache) { return kSlice + cache.substr(sizeof(kCache) - 1); }

const ValueInfo * find(const std::vector<ValueInfo> & infos, const std::string & name) {
    const auto it = std::find_if(infos.begin(), infos.end(), [&](const ValueInfo & i) { return i.name == name; });
    return it == infos.end() ? nullptr : &*it;
}

// Memory that the runtime can use as it is, with room after it that vector code may read
Tensor aligned(DType dtype, const Shape & shape) {
    constexpr size_t kAlignment = 64;
    const size_t     size       = element_count(shape) * dtype_size(dtype);
    const auto       owner      = std::make_shared<std::vector<uint8_t>>(size + 2 * kAlignment);
    const size_t     over       = reinterpret_cast<uintptr_t>(owner->data()) % kAlignment;
    return Tensor(dtype, shape, owner->data() + (over ? kAlignment - over : 0), owner);
}

// What all signatures share
struct Parts {
    struct Cache {
        ValueInfo info; // as an input of the result
        size_t    axis; // the dimension of tokens
    };
    std::shared_ptr<Session> graph, aux;
    // The signatures of `graph` by the name without a length, and then by length
    std::map<std::string, std::map<size_t, std::string>> names;
    std::vector<Cache>                                   caches;
    std::vector<size_t>                                  lengths;

    // "prefill_128" and "mask" -> "prefill_mask_128"; with the length of the cache when the graph has several
    std::shared_ptr<Session> helper(const std::string & step, const char * what, size_t length) const {
        const size_t      end   = std::min(step.find('_'), step.size());
        const std::string name  = step.substr(0, end) + "_" + what + step.substr(end), full = name + kLength + std::to_string(length);
        const auto        known = aux->signatures();
        for (const auto & n : { full, name }) {
            if (std::find(known.begin(), known.end(), n) != known.end()) return aux->signature(n);
        }
        throw Error("the model for an NPU has no signature '" + name + "'");
    }
};

class NpuBinding final : public Binding {
public:
    NpuBinding(std::shared_ptr<const Parts> parts, std::string step, size_t tokens) : parts_(std::move(parts)), step_(std::move(step)), tokens_(tokens), caches_(parts_->caches.size()) {}

    void input(const std::string & name, ValuePtr value) override {
        if (!value) throw Error("input '" + name + "' is null");
        for (size_t i = 0; i < caches_.size(); ++i) {
            if (parts_->caches[i].info.name != name) continue;
            caches_[i] = std::move(value);
            graph_.reset(); // the length can be another one
            return;
        }
        inputs_[name] = std::move(value);
    }
    void output(const std::string & name, ValuePtr memory) override {
        for (size_t i = 0; i < caches_.size(); ++i) {
            if (parts_->caches[i].info.name != name) continue;
            if (memory != caches_[i]) throw Error("the cache '" + name + "' can only be written in place");
            return;
        }
        if (graph_) graph_->output(name, memory);
        outputs_[name] = { std::move(memory), Place::cpu };
    }
    void output(const std::string & name, Place place) override {
        if (starts_with(name, kCache)) throw Error("the cache '" + name + "' can only be written in place");
        if (graph_) graph_->output(name, place);
        outputs_[name] = { nullptr, place };
    }
    void drop_output(const std::string & name) override {
        if (graph_) graph_->drop_output(name);
        outputs_.erase(name);
    }

    void run() override {
        if (!graph_) prepare();
        const Tensor positions = given("input_pos").to_cpu();
        if (positions.dtype() != DType::i32 || positions.shape() != Shape{ static_cast<int64_t>(tokens_) }) throw Error("the input 'input_pos' has the wrong type or shape");
        const int64_t first = positions.as<int32_t>()[0];
        if (first < 0 || static_cast<size_t>(first) + tokens_ > length_) throw Error("the key/value cache is full");

        Tensor step(DType::i32, step_shape_);
        *step.as<int32_t>() = static_cast<int32_t>(first);
        mask_->input("time_step", make_value(step));
        mask_->input("input_tokens", inputs_.at("input_tokens"));
        rope_->input("input_pos", inputs_.at("input_pos"));
        mask_->run();
        rope_->run();
        for (const auto & [name, value] : inputs_) {
            if (name != "input_pos" && name != "input_tokens") graph_->input(name, value);
        }
        graph_->run();
        for (size_t i = 0; i < caches_.size(); ++i) write(i, static_cast<size_t>(first));
    }

    ValuePtr value(const std::string & name) const override {
        for (size_t i = 0; i < caches_.size(); ++i) {
            if (parts_->caches[i].info.name == name) return caches_[i];
        }
        if (!graph_) throw Error("the output '" + name + "' is not bound");
        return graph_->value(name);
    }

private:
    struct Output {
        ValuePtr memory; // null: `place` says where
        Place    place;
    };

    const Value & given(const char * name) const {
        const auto it = inputs_.find(name);
        if (it == inputs_.end()) throw Error(std::string("the graph needs the input '") + name + "'");
        return *it->second;
    }

    // For the length that the cache has now
    void prepare() {
        for (size_t i = 0; i < caches_.size(); ++i) {
            const auto & cache = parts_->caches[i];
            if (!caches_[i]) throw Error("the graph needs the input '" + cache.info.name + "'");
            const auto length = static_cast<size_t>(caches_[i]->shape().at(cache.axis));
            if (i && length != length_) throw Error("the caches of the decoder have different lengths");
            length_ = length;
        }
        given("input_tokens");
        given("input_pos");
        const auto name = parts_->names.at(step_).find(length_);
        if (name == parts_->names.at(step_).end()) throw Error("the model has no signature for a cache of " + std::to_string(length_) + " tokens");
        graph_session_ = parts_->graph->signature(name->second);
        mask_session_  = parts_->helper(step_, "mask", length_);
        rope_session_  = parts_->helper(step_, "rope", length_);
        auto graph     = graph_session_->bind();
        mask_          = mask_session_->bind();
        rope_          = rope_session_->bind();

        for (const auto & in : mask_session_->inputs()) {
            if (in.name == "time_step") {
                step_shape_ = in.shape;
                if (in.dtype != DType::i32 || element_count(in.shape) != 1) throw Error("the mask of the model for an NPU is made in an unknown way");
            } else if (in.name == "valid_mask") {
                // Padding only comes after the tokens, which do not see it.
                mask_->input(in.name, make_value(to_ones(in)));
            } else if (in.name != "input_tokens") {
                throw Error("the mask of the model for an NPU needs the input '" + in.name + "', which is not supported");
            }
        }
        const std::pair<Session *, Binding *> helpers[] = { { mask_session_.get(), mask_.get() }, { rope_session_.get(), rope_.get() } };
        for (const auto & in : graph_session_->inputs()) {
            if (starts_with(in.name, kCache)) {
                const auto it = std::find_if(parts_->caches.begin(), parts_->caches.end(), [&](const auto & c) { return c.info.name == in.name; });
                if (it == parts_->caches.end()) throw Error("the model for an NPU does not return the cache '" + in.name + "'");
                graph->input(in.name, caches_[static_cast<size_t>(it - parts_->caches.begin())]);
                continue;
            }
            for (const auto & [session, binding] : helpers) {
                const ValueInfo * out = find(session->outputs(), in.name);
                if (!out) continue;
                if (out->dtype != in.dtype || element_count(out->shape) != element_count(in.shape) || (out->quantization && in.quantization && *out->quantization != *in.quantization)) {
                    throw Error("the model for an NPU has two kinds of '" + in.name + "'");
                }
                // Both use the same memory, in which only the shape can differ.
                const Tensor memory = aligned(in.dtype, out->shape);
                binding->output(in.name, make_value(memory));
                graph->input(in.name, make_value(Tensor(in.dtype, in.shape, const_cast<void *>(memory.data()), std::make_shared<Tensor>(memory))));
            }
        }
        slices_.clear();
        for (const auto & cache : parts_->caches) {
            const ValueInfo * out = find(graph_session_->outputs(), slice_of(cache.info.name));
            if (!out) throw Error("the model for an NPU does not return the cache '" + cache.info.name + "'");
            Shape shape       = cache.info.shape;
            shape[cache.axis] = static_cast<int64_t>(tokens_);
            if (out->shape != shape || out->dtype != cache.info.dtype || out->quantization != cache.info.quantization) throw Error("the cache '" + cache.info.name + "' has another type or shape as an output");
            slices_.push_back(aligned(out->dtype, out->shape));
            graph->output(out->name, make_value(slices_.back()));
        }
        for (const auto & [output, to] : outputs_) {
            if (to.memory) graph->output(output, to.memory);
            else graph->output(output, to.place);
        }
        graph_ = std::move(graph);
    }

    static Tensor to_ones(const ValueInfo & in) {
        Tensor out(in.dtype, in.shape);
        if (in.dtype != DType::boolean) throw Error("the input '" + in.name + "' has an unknown type");
        std::memset(out.data(), 1, out.bytes());
        return out;
    }

    // Writes the new tokens to cache i, from token `first` on.
    void write(size_t i, size_t first) {
        const auto & cache = parts_->caches[i];
        const auto & from  = slices_[i];
        size_t       rows = 1, token = dtype_size(from.dtype());
        for (size_t d = 0; d < cache.axis; ++d) rows *= static_cast<size_t>(from.shape()[d]);
        for (size_t d = cache.axis + 1; d < from.shape().size(); ++d) token *= static_cast<size_t>(from.shape()[d]);
        const size_t size = tokens_ * token;
        const bool   done = graph_session_->edit(caches_[i], [&](void * memory) {
            for (size_t row = 0; row < rows; ++row) {
                std::memcpy(static_cast<uint8_t *>(memory) + (row * length_ + first) * token, static_cast<const uint8_t *>(from.data()) + row * size, size);
            }
        });
        if (!done) throw Error("cannot write to the key/value cache");
    }

    std::shared_ptr<const Parts>    parts_;
    std::string                     step_; // the signature, without a length
    size_t                          tokens_, length_ = 0;
    std::vector<ValuePtr>           caches_;
    std::vector<Tensor>             slices_;
    std::map<std::string, ValuePtr> inputs_;
    std::map<std::string, Output>   outputs_;
    Shape                           step_shape_;
    std::shared_ptr<Session>        graph_session_, mask_session_, rope_session_;
    std::unique_ptr<Binding>        graph_, mask_, rope_; // no graph_: prepare() has to run
};

class NpuDecoder final : public Session {
public:
    NpuDecoder(std::shared_ptr<const Parts> parts, std::string step) : parts_(std::move(parts)), step_(std::move(step)) {
        const auto graph = parts_->graph->signature(parts_->names.at(step_).begin()->second);
        const auto rope  = parts_->helper(step_, "rope", parts_->lengths.front());
        const auto mask  = parts_->helper(step_, "mask", parts_->lengths.front());
        for (const auto & in : graph->inputs()) {
            if (!starts_with(in.name, kCache) && !find(mask->outputs(), in.name) && !find(rope->outputs(), in.name)) inputs_.push_back(in);
        }
        for (const auto & [session, name] : { std::pair(rope, "input_pos"), std::pair(mask, "input_tokens") }) {
            const ValueInfo * in = find(session->inputs(), name);
            if (!in || in->dtype != DType::i32) throw Error(std::string("the model for an NPU does not take '") + name + "'");
            inputs_.push_back(*in);
        }
        tokens_ = element_count(inputs_.back().shape);
        for (const auto & cache : parts_->caches) {
            inputs_.push_back(cache.info);
            outputs_.push_back(cache.info);
            outputs_.back().in_place         = cache.info.name;
            outputs_.back().in_place_lengths = parts_->lengths;
        }
        for (const auto & out : graph->outputs()) {
            if (!starts_with(out.name, kSlice)) outputs_.push_back(out);
        }
    }

    const std::vector<ValueInfo> & inputs() const override { return inputs_; }
    const std::vector<ValueInfo> & outputs() const override { return outputs_; }

    std::vector<std::string> signatures() const override {
        std::vector<std::string> out;
        for (const auto & [name, lengths] : parts_->names) out.push_back(name);
        return out;
    }
    std::shared_ptr<Session> signature(const std::string & name) override {
        return parts_->names.count(name) ? std::make_shared<NpuDecoder>(parts_, name) : Session::signature(name);
    }

    std::unique_ptr<Binding> bind() override { return std::make_unique<NpuBinding>(parts_, step_, tokens_); }

    ValuePtr allocate(const std::string & name, const Shape & shape) override {
        const auto & decode = parts_->names.at("decode"); // it takes all of the cache
        for (const auto & cache : parts_->caches) {
            if (cache.info.name != name) continue;
            const auto it = decode.find(static_cast<size_t>(shape.at(cache.axis)));
            if (it == decode.end()) throw Error("the model has no signature for a cache of " + std::to_string(shape[cache.axis]) + " tokens");
            return parts_->graph->signature(it->second)->allocate(name, shape);
        }
        return Session::allocate(name, shape);
    }
    bool edit(const ValuePtr & memory, const std::function<void(void *)> & change) override { return parts_->graph->edit(memory, change); }

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted) override {
        const auto               binding = bind();
        std::vector<std::string> names   = wanted;
        if (names.empty()) {
            for (const auto & o : outputs_) names.push_back(o.name);
        }
        for (const auto & [name, value] : feeds) binding->input(name, value);
        for (const auto & name : names) {
            if (!starts_with(name, kCache)) binding->output(name, Place::device);
        }
        binding->run();
        ValueMap out;
        for (const auto & name : names) out[name] = binding->value(name);
        return out;
    }

private:
    std::shared_ptr<const Parts> parts_;
    std::string                  step_;
    size_t                       tokens_ = 0;
    std::vector<ValueInfo>       inputs_, outputs_;
};

} // namespace

std::shared_ptr<Session> make_npu_decoder(std::shared_ptr<Session> graph, std::shared_ptr<Session> aux) {
    auto parts   = std::make_shared<Parts>();
    parts->graph = std::move(graph);
    parts->aux   = std::move(aux);
    for (const auto & name : parts->graph->signatures()) {
        const std::string step = name.substr(0, name.find(kLength));
        if (step != "decode" && !starts_with(step, "prefill_")) continue; // such as those that check guesses
        const auto        signature = parts->graph->signature(name);
        const ValueInfo * tokens    = find(signature->inputs(), "embeddings");
        const auto        mask      = std::find_if(signature->inputs().begin(), signature->inputs().end(), [](const ValueInfo & in) { return starts_with(in.name, "mask"); });
        if (!tokens || tokens->shape.size() < 2 || mask == signature->inputs().end() || mask->shape.empty() || mask->shape.back() <= tokens->shape[1]) {
            throw Error("the signature '" + name + "' of the model for an NPU is not one of a decoder");
        }
        // The mask is for the cache and the tokens after it.
        parts->names[step][static_cast<size_t>(mask->shape.back() - tokens->shape[1])] = name;
    }
    const auto decode = parts->names.find("decode");
    if (decode == parts->names.end()) throw Error("the model for an NPU has no signature 'decode'");
    for (const auto & [length, name] : decode->second) parts->lengths.push_back(length);
    for (auto it = parts->names.begin(); it != parts->names.end();) {
        const bool all = std::all_of(parts->lengths.begin(), parts->lengths.end(), [&](size_t length) { return it->second.count(length) > 0; });
        it             = all ? std::next(it) : parts->names.erase(it);
    }

    const auto first = parts->graph->signature(decode->second.begin()->second);
    for (const auto & in : first->inputs()) {
        if (!starts_with(in.name, kCache)) continue;
        const ValueInfo * slice = find(first->outputs(), slice_of(in.name));
        const Shape &     one   = in.shape;
        size_t            differs = 0; // the dimension of tokens; another one can be as long as the cache
        while (slice && slice->shape.size() == one.size() && differs < one.size() && slice->shape[differs] == one[differs]) ++differs;
        if (differs >= one.size() || one[differs] != static_cast<int64_t>(parts->lengths.front())) throw Error("the cache '" + in.name + "' has an unknown shape");
        Parts::Cache cache{ in, differs };
        cache.info.shape[differs] = -1;
        parts->caches.push_back(std::move(cache));
    }
    if (parts->caches.empty()) throw Error("the model for an NPU has no key/value cache");
    return std::make_shared<NpuDecoder>(std::move(parts), "decode");
}

} // namespace transformers
