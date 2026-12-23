#include "models/common/tflite_graph.h"

#include "transformers/error.h"
#include "transformers/model.h"
#include "utils/json.h"
#include "utils/string.h"
#include "utils/tensor_conversion.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>

namespace transformers {

namespace {

using Infos = std::vector<ValueInfo>;

bool is_integer(DType t) { return t == DType::i64 || t == DType::i32 || t == DType::boolean; }

bool is_real(const ValueInfo & v) { return v.quantization || v.dtype == DType::f32 || v.dtype == DType::f16; }

ValueInfo * find(Infos & infos, const std::string & name) {
    const auto it = std::find_if(infos.begin(), infos.end(), [&](const ValueInfo & v) { return v.name == name; });
    return it == infos.end() ? nullptr : &*it;
}

// The number at the end of "args_2", "Identity_1" and "output_0"; 0 when there is none
size_t number_of(const std::string & name) {
    const size_t digits = name.find_last_not_of("0123456789") + 1;
    return digits < name.size() && name.size() - digits < 7 ? std::stoul(name.substr(digits)) : 0;
}

// "serving_default_input_ids:0" -> "input_ids", and the other names that converters and older models have
std::string usual_name(std::string name) {
    constexpr char kServing[] = "serving_default_";
    if (starts_with(name, kServing)) name.erase(0, sizeof(kServing) - 1);
    if (ends_with(name, ":0")) name.resize(name.size() - 2);
    static const std::map<std::string, const char *> names{
        { "ids", "input_ids" }, { "input_word_ids", "input_ids" }, { "input_mask", "attention_mask" }, { "mask", "attention_mask" }, { "segment_ids", "token_type_ids" }, { "input_type_ids", "token_type_ids" },
    };
    const auto it = names.find(name);
    return it == names.end() ? name : it->second;
}

const std::set<std::string> kInputs{ "input_ids", "attention_mask", "token_type_ids", "position_ids", "pixel_values", "pixel_mask", "input_values", "input_features", "inputs_embeds",
                                     "decoder_input_ids", "decoder_attention_mask", "encoder_hidden_states", "encoder_attention_mask" };
const std::set<std::string> kOutputs{ "logits", "last_hidden_state", "pooler_output", "start_logits", "end_logits", "pred_boxes", "predicted_depth", "reconstruction", "token_embeddings",
                                      "sentence_embedding", "image_embeds", "text_embeds", "logits_per_image", "logits_per_text", "logits_per_audio", "encoder_hidden_states" };

// Those whose dimension 1 is that of tokens
const std::set<std::string> kByToken{ "input_ids", "attention_mask", "token_type_ids", "position_ids", "inputs_embeds", "decoder_input_ids", "decoder_attention_mask", "encoder_hidden_states",
                                      "encoder_attention_mask" };

bool has_architecture(const nlohmann::json & config, std::initializer_list<const char *> parts) {
    const auto it = config.find("architectures");
    if (it == config.end() || !it->is_array()) return false;
    return std::any_of(it->begin(), it->end(), [&](const nlohmann::json & a) {
        return a.is_string() && std::any_of(parts.begin(), parts.end(), [&](const char * part) { return a.get_ref<const std::string &>().find(part) != std::string::npos; });
    });
}

void name_inputs(Infos & inputs, const nlohmann::json & config) {
    std::vector<ValueInfo *> integers, reals;
    for (auto & in : inputs) {
        in.name = usual_name(in.name);
        if (kInputs.count(in.name)) continue;
        // A mask can be of real numbers. It has the shape of the tokens.
        const bool mask = in.shape.size() == 2 && std::any_of(inputs.begin(), inputs.end(), [&](const ValueInfo & other) { return !is_real(other) && other.shape == in.shape; });
        (is_real(in) && in.shape.size() > 1 && !mask ? reals : integers).push_back(&in);
    }
    const auto give = [&](ValueInfo & in, const char * name) {
        if (!find(inputs, name)) in.name = name;
    };
    // "args_0" and so on are the arguments of forward(), whose order is the same for all encoders. Other names say nothing.
    const bool arguments = std::all_of(integers.begin(), integers.end(), [](const ValueInfo * in) { return starts_with(in->name, "args_"); });
    if (integers.size() == 1 || arguments) {
        std::sort(integers.begin(), integers.end(), [](const ValueInfo * a, const ValueInfo * b) { return number_of(a->name) < number_of(b->name); });
        const char * const usual[] = { "input_ids", "attention_mask", "token_type_ids" };
        for (size_t i = 0, next = 0; i < integers.size(); ++i) {
            while (next < 3 && find(inputs, usual[next])) ++next;
            if (next < 3 && integers[i]->shape.size() == 2) integers[i]->name = usual[next];
        }
    }
    if (reals.size() != 1) return;
    ValueInfo & in = *reals[0];
    if (in.shape.size() == 4) give(in, "pixel_values");
    if (in.shape.size() == 3) give(in, string_or(config, "model_type") == "audio-spectrogram-transformer" ? "input_values" : "input_features");
    if (in.shape.size() == 2) give(in, "input_values");
}

void name_outputs(Infos & outputs, const nlohmann::json & config, const std::string & stem) {
    std::vector<ValueInfo *> all;
    bool                     named = false;
    for (auto & out : outputs) {
        // The numbers of this name are those of the names in alphabetical order, so they say something else than others do.
        if (outputs.size() > 1 && out.name.find("PartitionedCall:") != std::string::npos) return;
        out.name = usual_name(out.name);
        named |= kOutputs.count(out.name) > 0;
        all.push_back(&out);
    }
    if (named) return;
    std::stable_sort(all.begin(), all.end(), [](const ValueInfo * a, const ValueInfo * b) { return number_of(a->name) < number_of(b->name); });

    const auto * labels = find_object(config, "id2label");
    const auto   count  = labels ? static_cast<int64_t>(labels->size()) : 0;
    // The first of so many dimensions, 0 for any number, that `fits`
    const auto   first  = [&](size_t rank, const auto & fits) -> ValueInfo * {
        for (ValueInfo * out : all) {
            if (!kOutputs.count(out->name) && is_real(*out) && (rank == 0 || out->shape.empty() || out->shape.size() == rank) && fits(out->shape)) return out;
        }
        return nullptr;
    };
    const auto any  = [](const Shape &) { return true; };
    const auto give = [](ValueInfo * out, const char * name) {
        if (out) out->name = name;
    };
    if (starts_with(stem, "encoder")) return give(first(3, any), "last_hidden_state");
    if (has_architecture(config, { "ForQuestionAnswering" })) {
        if (all.size() != 2) return;
        give(all[0], "start_logits");
        return give(all[1], "end_logits");
    }
    if (has_architecture(config, { "ForObjectDetection" })) {
        const auto boxes = [](const Shape & s) { return !s.empty() && s.back() == 4; };
        if (all.size() == 1) return;
        give(first(3, boxes), "pred_boxes");
        return give(first(3, [&](const Shape & s) { return !boxes(s); }), "logits");
    }
    if (has_architecture(config, { "ForDepthEstimation" })) return give(first(0, any), "predicted_depth");
    if (has_architecture(config, { "ForImageSuperResolution" })) return give(first(4, any), "reconstruction");
    if (has_architecture(config, { "TextModelWithProjection" })) return give(first(2, any), "text_embeds");
    if (has_architecture(config, { "VisionModelWithProjection" })) return give(first(2, any), "image_embeds");
    if (has_architecture(config, { "For", "LMHead", "MTModel" })) {
        ValueInfo * out = count > 1 ? first(0, [&](const Shape & s) { return std::find(s.begin(), s.end(), count) != s.end(); }) : nullptr;
        return give(out ? out : first(0, any), "logits");
    }
    if (has_architecture(config, { "Model" }) || (!config.contains("architectures") && !labels)) {
        give(first(3, any), "last_hidden_state");
        give(first(2, [](const Shape & s) { return !s.empty(); }), "pooler_output");
    }
}

Tensor cast(const Tensor & from, const ValueInfo & to) {
    if (from.dtype() == to.dtype) return from;
    if (from.dtype() == DType::f32) return from_float(to, from.shape(), from.as<float>());
    if (from.dtype() == DType::f16) {
        const Tensor numbers = to_float(*make_value(from));
        return to.dtype == DType::f32 ? numbers : from_float(to, from.shape(), numbers.as<float>());
    }
    std::vector<int64_t> values(from.count());
    const auto           read = [&](const auto * x) { std::copy_n(x, values.size(), values.begin()); };
    if (from.dtype() == DType::i64) read(from.as<int64_t>());
    else if (from.dtype() == DType::i32) read(from.as<int32_t>());
    else if (from.dtype() == DType::boolean) read(from.as<uint8_t>());
    else throw Error("the input '" + to.name + "' cannot be made of " + dtype_name(from.dtype()));
    return to_integers(to.dtype, from.shape(), values);
}

// Dimension 1 becomes `length`: the end is cut, or filled with `padding`.
Tensor with_length(const Tensor & from, int64_t length, int64_t padding = 0) {
    Shape shape = from.shape();
    if (shape[1] == length) return from;
    shape[1]          = length;
    Tensor       out  = padding && is_integer(from.dtype()) ? to_integers(from.dtype(), shape, std::vector<int64_t>(element_count(shape), padding)) : Tensor(from.dtype(), shape);
    const size_t rows = static_cast<size_t>(shape[0]);
    if (!rows || !out.bytes() || !from.bytes()) return out;
    const size_t x = from.bytes() / rows, y = out.bytes() / rows;
    for (size_t r = 0; r < rows; ++r) std::memcpy(static_cast<uint8_t *>(out.data()) + r * y, static_cast<const uint8_t *>(from.data()) + r * x, std::min(x, y));
    return out;
}

// [n, channels, height, width] -> [n, height, width, channels]
Tensor channels_to_end(const Tensor & from) {
    const Shape & s = from.shape();
    Tensor        out      = Tensor::uninitialized(DType::f32, { s[0], s[2], s[3], s[1] });
    const size_t  channels = static_cast<size_t>(s[1]), pixels = static_cast<size_t>(s[2] * s[3]);
    for (size_t n = 0; n < static_cast<size_t>(s[0]); ++n) {
        const float * x = from.as<float>() + n * channels * pixels;
        float *       y = out.as<float>() + n * channels * pixels;
        for (size_t c = 0; c < channels; ++c) {
            for (size_t p = 0; p < pixels; ++p) y[p * channels + c] = x[c * pixels + p];
        }
    }
    return out;
}

// The other way
Tensor channels_to_front(const Tensor & from) {
    const Shape & s = from.shape();
    Tensor        out      = Tensor::uninitialized(DType::f32, { s[0], s[3], s[1], s[2] });
    const size_t  channels = static_cast<size_t>(s[3]), pixels = static_cast<size_t>(s[1] * s[2]);
    for (size_t n = 0; n < static_cast<size_t>(s[0]); ++n) {
        const float * x = from.as<float>() + n * channels * pixels;
        float *       y = out.as<float>() + n * channels * pixels;
        for (size_t c = 0; c < channels; ++c) {
            for (size_t p = 0; p < pixels; ++p) y[c * pixels + p] = x[p * channels + c];
        }
    }
    return out;
}

Tensor join(const std::vector<Tensor> & rows) {
    if (rows.size() == 1) return rows[0];
    Shape shape = rows[0].shape();
    if (shape.empty()) throw Error("the graph takes one input at a time, and its output has no dimension for more");
    shape[0]           = static_cast<int64_t>(rows.size()) * shape[0];
    Tensor       out   = Tensor::uninitialized(rows[0].dtype(), shape);
    const size_t bytes = rows[0].bytes();
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].shape() != rows[0].shape()) throw Error("the graph returned different shapes for the rows of a batch");
        std::memcpy(static_cast<uint8_t *>(out.data()) + i * bytes, rows[i].data(), bytes);
    }
    return out;
}

class TfliteGraph final : public Session {
public:
    TfliteGraph(std::shared_ptr<Session> graph, const nlohmann::json & config, const std::string & stem)
        : graph_(std::move(graph)), padding_(find_integer(config, { "pad_token_id" }).value_or(0)), inputs_(graph_->inputs()), outputs_(graph_->outputs()) {
        name_inputs(inputs_, config);
        name_outputs(outputs_, config, stem);
        const auto * names  = find_object(config, "id2label");
        const auto   labels = names ? static_cast<int64_t>(names->size()) : 0;
        const auto   channels = [](int64_t n) { return n == 1 || n == 3 || n == 4; };
        for (auto & in : inputs_) {
            Shape & s = in.shape;
            Input   how;
            how.length = kByToken.count(in.name) && s.size() > 1 && s[1] > 0 ? s[1] : 0;
            how.turned = in.name == "pixel_values" && s.size() == 4 && channels(s[3]) && !channels(s[1]);
            how.one    = !s.empty() && s[0] == 1;
            if (in.name == "input_ids" || (in.name == "decoder_input_ids" && !find(inputs_, "input_ids"))) {
                length_ = how.length;
                ids_    = in.name;
            }
            if (in.name == "encoder_attention_mask") encoder_mask_ = true;
            if (how.one) s[0] = -1;
            if (how.length) s[1] = -1;
            if (how.turned) s = { s[0], s[3], s[1], s[2] };
            if (is_real(in)) {
                in.dtype = DType::f32;
                in.quantization.reset();
            }
            how_.push_back(how);
        }
        for (auto & out : outputs_) {
            Shape & s = out.shape;
            const bool turned = s.size() == 4 && ((out.name == "logits" && labels > 1 && s[3] == labels && s[1] != labels) || (out.name == "predicted_depth" && s[3] == 1 && s[1] != 1) ||
                                                  (out.name == "reconstruction" && channels(s[3]) && !channels(s[1])));
            turned_.push_back(turned);
            if (turned) s = { s[0], s[3], s[1], s[2] };
            if (is_real(out)) {
                out.dtype = DType::f32;
                out.quantization.reset();
            }
            if (!s.empty() && s[0] == 1) s[0] = -1;
            if (by_token(out, s)) s[1] = -1;
        }
    }

    const Infos & inputs() const override { return inputs_; }
    const Infos & outputs() const override { return outputs_; }
    bool          same_in_parts() const override { return graph_->same_in_parts(); }
    size_t        length() const { return static_cast<size_t>(length_); }

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted) override {
        std::vector<ValuePtr> values;
        int64_t               rows = 1, tokens = 0;
        for (size_t i = 0; i < inputs_.size(); ++i) {
            const auto it = feeds.find(inputs_[i].name);
            if (it == feeds.end()) throw Error("the graph needs the input '" + inputs_[i].name + "'");
            const Shape shape = it->second->shape();
            if (inputs_[i].name == ids_ && shape.size() > 1) tokens = shape[1];
            if (how_[i].one && !shape.empty() && shape[0] != 1) {
                if (rows != 1 && rows != shape[0]) throw Error("the inputs of the graph have " + std::to_string(rows) + " and " + std::to_string(shape[0]) + " rows");
                rows = shape[0];
            }
            values.push_back(prepare(i, it->second));
        }

        std::vector<size_t>      picked;
        std::vector<std::string> names;
        for (size_t i = 0; i < outputs_.size(); ++i) {
            if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), outputs_[i].name) == wanted.end()) continue;
            picked.push_back(i);
            names.push_back(graph_->outputs()[i].name);
        }
        for (const auto & name : wanted) {
            if (!find(outputs_, name)) throw Error("the graph has no output '" + name + "'");
        }

        std::vector<std::vector<Tensor>> parts(picked.size());
        ValueMap                         out;
        for (int64_t row = 0; row < rows; ++row) {
            ValueMap given;
            for (size_t i = 0; i < inputs_.size(); ++i) {
                given[graph_->inputs()[i].name] = rows > 1 && how_[i].one && values[i]->shape()[0] > 1 ? row_of(values[i]->to_cpu(), row) : values[i];
            }
            const ValueMap got = graph_->run(given, names);
            for (size_t k = 0; k < picked.size(); ++k) {
                const ValuePtr & value = got.at(names[k]);
                if (rows == 1 && !changes(picked[k], *value, tokens)) out[outputs_[picked[k]].name] = value;
                else parts[k].push_back(finish(picked[k], *value, tokens));
            }
        }
        for (size_t k = 0; k < picked.size(); ++k) {
            if (parts[k].empty()) continue;
            const std::string & name = outputs_[picked[k]].name;
            Tensor              all  = join(parts[k]);
            // One image with many texts: each run made one column of it.
            const auto media = feeds.find(name == "logits_per_audio" ? "input_features" : "pixel_values");
            if (rows > 1 && (name == "logits_per_image" || name == "logits_per_audio") && media != feeds.end() && media->second->shape().at(0) == 1) all = view(all, { 1, rows });
            out[name] = make_value(all);
        }
        return out;
    }

private:
    struct Input {
        int64_t length = 0;     // of texts, when it is fixed
        bool    one    = false; // it takes one row at a time
        bool    turned = false; // it has the channels last
    };

    static ValuePtr row_of(const Tensor & all, int64_t row) {
        Shape shape = all.shape();
        shape[0]    = 1;
        const size_t count = element_count(shape);
        return make_value(view(all, std::move(shape), static_cast<size_t>(row) * count));
    }

    // Whether dimension 1 of an output is that of the tokens of the text. With two dimensions the other can be of the same size.
    bool by_token(const ValueInfo & out, const Shape & shape) const {
        if (!length_ || shape.size() < 2 || shape[1] != length_) return false;
        return shape.size() == 3 || out.name == "start_logits" || out.name == "end_logits";
    }

    ValuePtr prepare(size_t i, const ValuePtr & value) const {
        const ValueInfo & to   = graph_->inputs()[i];
        const Input &     how  = how_[i];
        const Shape       had  = value->shape();
        if (const Shape & takes = inputs_[i].shape; inputs_[i].name == "pixel_values" && had.size() == 4 && takes.size() == 4) {
            const auto differs = [&](size_t d) { return takes[d] > 0 && takes[d] != had[d]; };
            const auto size    = [](const Shape & s) { return std::to_string(s[3]) + "x" + std::to_string(s[2]); };
            if (differs(2) || differs(3)) throw Error("the graph takes images of " + size(takes) + " pixels, and preprocessor_config.json makes them " + size(had) + ": change the sizes in it");
        }
        const bool        pads = how.length && had.size() > 1 && had[1] != how.length;
        if (!pads && !how.turned && value->dtype() == to.dtype) return value;
        if (pads && had[1] > how.length) throw Error("the text has " + std::to_string(had[1]) + " tokens, and the graph takes " + std::to_string(how.length));
        // A decoder that does not know where a text ends would read the padding.
        if (pads && inputs_[i].name == "encoder_hidden_states" && !encoder_mask_) throw Error("the graph takes " + std::to_string(how.length) + " encoder states without a mask, and there are " + std::to_string(had[1]));
        Tensor tensor = value->to_cpu();
        if (how.turned) {
            if (tensor.dtype() != DType::f32 || had.size() != 4) throw Error("the graph takes images as real numbers");
            tensor = channels_to_end(tensor);
        }
        if (pads) tensor = with_length(tensor, how.length, ends_with(inputs_[i].name, "input_ids") ? padding_ : 0);
        ValueInfo named = to;
        named.name      = inputs_[i].name;
        return make_value(cast(tensor, named));
    }

    bool changes(size_t i, const Value & value, int64_t tokens) const {
        return turned_[i] || (is_real(graph_->outputs()[i]) && value.dtype() != DType::f32) || (by_token(outputs_[i], value.shape()) && tokens != length_);
    }

    Tensor finish(size_t i, const Value & value, int64_t tokens) const {
        const ValueInfo & from   = graph_->outputs()[i];
        Tensor            tensor = is_real(from) ? to_float(value, from.quantization) : value.to_cpu();
        if (turned_[i]) tensor = channels_to_front(tensor);
        return by_token(outputs_[i], tensor.shape()) ? with_length(tensor, tokens) : tensor;
    }

    std::shared_ptr<Session> graph_;
    int64_t                  padding_;
    Infos                    inputs_, outputs_;
    std::vector<Input>       how_;    // of each input
    std::vector<bool>        turned_; // of each output: it has the channels last
    int64_t                  length_ = 0;
    std::string              ids_; // the input that has the text
    bool                     encoder_mask_ = false;
};

// A decoder that reads all tokens in each step. What it has for a cache are the tokens, in the form of a StaticCache when the graph
// has a length, and of one that grows when it has none.
class WithoutCache final : public Session {
public:
    WithoutCache(std::shared_ptr<Session> graph, size_t length) : graph_(std::move(graph)), length_(length ? static_cast<int64_t>(length) : -1) {
        for (const auto & in : graph_->inputs()) {
            if (ends_with(in.name, "input_ids")) ids_ = in.name;
            else if (ends_with(in.name, "attention_mask") && !starts_with(in.name, "encoder")) mask_ = in.name;
            else if (in.name == "position_ids") positions_ = true;
            else inputs_.push_back(in);
        }
        const auto add = [](Infos & to, const char * name, DType dtype, Shape shape) {
            ValueInfo v;
            v.name  = name;
            v.dtype = dtype;
            v.shape = std::move(shape);
            to.push_back(std::move(v));
        };
        add(inputs_, "input_ids", DType::i64, { -1, -1 });
        add(inputs_, "cache_position", DType::i64, { -1 });
        add(inputs_, kPast, DType::i64, { -1, 1, length_, 1 });
        ValueInfo logits = *find(outputs_ = graph_->outputs(), "logits");
        outputs_         = { std::move(logits) };
        add(outputs_, kPresent, DType::i64, { -1, 1, length_, 1 });
    }

    const Infos & inputs() const override { return inputs_; }
    const Infos & outputs() const override { return outputs_; }
    bool          same_in_parts() const override { return false; } // it would only run the first part again

    ValueMap run(const ValueMap & feeds, const std::vector<std::string> & wanted) override {
        const Tensor ids = feeds.at("input_ids")->to_cpu(), past = feeds.at(kPast)->to_cpu();
        const auto   first = static_cast<size_t>(feeds.at("cache_position")->to_cpu().as<int64_t>()[0]);
        const auto   rows = static_cast<size_t>(ids.shape()[0]), added = static_cast<size_t>(ids.shape()[1]), total = first + added;
        const size_t had = static_cast<size_t>(past.shape()[2]), room = length_ > 0 ? static_cast<size_t>(length_) : total;
        if (total > room) throw Error("the key/value cache is full");

        Tensor all(DType::i64, { ids.shape()[0], static_cast<int64_t>(total) }), present(DType::i64, { ids.shape()[0], 1, static_cast<int64_t>(room), 1 });
        for (size_t r = 0; r < rows; ++r) {
            int64_t * to = all.as<int64_t>() + r * total;
            std::copy_n(past.as<int64_t>() + r * had, first, to);
            std::copy_n(ids.as<int64_t>() + r * added, added, to + first);
            std::copy_n(to, total, present.as<int64_t>() + r * room);
        }
        ValueMap values = feeds;
        values[ids_]    = make_value(all);
        if (!mask_.empty()) values[mask_] = make_value(to_integers(DType::i64, all.shape(), std::vector<int64_t>(all.count(), 1)));
        if (positions_) {
            Tensor positions(DType::i64, all.shape());
            for (size_t i = 0; i < positions.count(); ++i) positions.as<int64_t>()[i] = static_cast<int64_t>(i % total);
            values["position_ids"] = make_value(positions);
        }
        ValueMap   out;
        const auto wants = [&](const char * name) { return wanted.empty() || std::find(wanted.begin(), wanted.end(), name) != wanted.end(); };
        if (wants(kPresent)) out[kPresent] = make_value(present);
        if (!wants("logits")) return out;
        const Tensor logits = graph_->run(values, { "logits" }).at("logits")->to_cpu();
        const Shape  shape  = logits.shape();
        if (shape.size() != 3 || shape[1] != static_cast<int64_t>(total)) throw Error("the decoder does not return logits for each token");
        // Those of the new tokens
        Tensor       some = Tensor::uninitialized(logits.dtype(), { shape[0], static_cast<int64_t>(added), shape[2] });
        const size_t step = logits.bytes() / rows / total;
        for (size_t r = 0; r < rows; ++r) std::memcpy(static_cast<uint8_t *>(some.data()) + r * added * step, static_cast<const uint8_t *>(logits.data()) + (r * total + first) * step, added * step);
        out["logits"] = make_value(some);
        return out;
    }

private:
    static constexpr const char * kPast    = "past_key_values.0.key";
    static constexpr const char * kPresent = "present.0.key";

    std::shared_ptr<Session> graph_;
    int64_t                  length_; // -1: any
    std::string              ids_, mask_;
    bool                     positions_ = false;
    Infos                    inputs_, outputs_;
};

} // namespace

std::shared_ptr<Session> adapt_tflite_graph(std::shared_ptr<Session> graph, const nlohmann::json & config, const std::string & stem) {
    const Infos & inputs = graph->inputs(), & outputs = graph->outputs();
    const bool    cached = std::any_of(inputs.begin(), inputs.end(), [](const ValueInfo & in) { return in.name.find("cache") != std::string::npos || starts_with(in.name, "past"); }) ||
                        std::any_of(outputs.begin(), outputs.end(), [](const ValueInfo & out) { return !out.in_place.empty(); });
    const bool    token  = inputs.size() == 1 && inputs[0].shape == Shape{ 1, 1 } && is_integer(inputs[0].dtype); // a table of embeddings
    if (cached || token || graph->signatures().size() > 1) return graph;

    auto       out     = std::make_shared<TfliteGraph>(std::move(graph), config, stem);
    Infos      in      = out->inputs(), results = out->outputs();
    const bool decodes = !starts_with(stem, "encoder") && has_architecture(config, { "ForCausalLM", "LMHeadModel", "ForConditionalGeneration", "MTModel" });
    const bool ids = find(in, "input_ids"), other = find(in, "decoder_input_ids");
    if (!decodes || ids == other || !find(results, "logits")) return out;
    return std::make_shared<WithoutCache>(out, out->length());
}

size_t text_length_of(const Session & graph) {
    const auto * adapted = dynamic_cast<const TfliteGraph *>(&graph);
    return adapted ? adapted->length() : 0;
}

} // namespace transformers
