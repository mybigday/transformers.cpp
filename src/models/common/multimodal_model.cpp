#include "models/common/multimodal_model.h"

#include "models/common/encoder_feature_cache.h"
#include "transformers/error.h"
#include "utils/json.h"
#include "utils/tensor_conversion.h"

#include <algorithm>
#include <cstring>

namespace transformers {

namespace {

std::vector<int64_t> to_whole(const Tensor & tensor, const std::string & name) {
    std::vector<int64_t> out(tensor.count());
    for (size_t i = 0; i < out.size(); ++i) {
        if (tensor.dtype() == DType::i64) out[i] = tensor.as<int64_t>()[i];
        else if (tensor.dtype() == DType::boolean) out[i] = tensor.as<uint8_t>()[i];
        else throw Error("'" + name + "' has a type that is not supported");
    }
    return out;
}

// Puts `features` in the places of a token.
void place(float * embeddings, const std::vector<int64_t> & ids, int64_t token, const Tensor & features, const char * what) {
    const auto rows = static_cast<size_t>(features.shape()[0]), size = static_cast<size_t>(features.shape()[1]);
    const auto places = static_cast<size_t>(std::count(ids.begin(), ids.end(), token));
    if (places != rows) throw Error("the prompt has " + std::to_string(places) + " tokens for " + what + ", but the model made " + std::to_string(rows) + " features");
    const float * from = features.as<float>();
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != token) continue;
        std::copy_n(from, size, embeddings + i * size);
        from += size;
    }
}

// Images of different sizes have zeros around them. A model that cannot be told which these are sees one at a time.
std::vector<ValueMap> without_padding(const Session & graph, const ValueMap & inputs) {
    const auto sizes = inputs.find("image_sizes");
    const auto takes = [&](const char * name) { return std::any_of(graph.inputs().begin(), graph.inputs().end(), [&](const auto & in) { return in.name == name; }); };
    const Tensor pixels = inputs.at("pixel_values")->to_cpu();
    if (sizes == inputs.end() || pixels.shape().size() != 4 || takes("image_sizes")) return { inputs };
    const Tensor          size  = sizes->second->to_cpu();
    const auto            count = static_cast<size_t>(pixels.shape()[0]), channels = static_cast<size_t>(pixels.shape()[1]), height = static_cast<size_t>(pixels.shape()[2]), width = static_cast<size_t>(pixels.shape()[3]);
    bool                  same  = true;
    for (size_t i = 0; i < count; ++i) same = same && size.as<int64_t>()[2 * i] == pixels.shape()[2] && size.as<int64_t>()[2 * i + 1] == pixels.shape()[3];
    if (same) return { inputs };
    std::vector<ValueMap> out;
    for (size_t i = 0; i < count; ++i) {
        const auto h = static_cast<size_t>(size.as<int64_t>()[2 * i]), w = static_cast<size_t>(size.as<int64_t>()[2 * i + 1]);
        Tensor     one = Tensor::uninitialized(DType::f32, { 1, pixels.shape()[1], static_cast<int64_t>(h), static_cast<int64_t>(w) });
        for (size_t c = 0; c < channels; ++c) {
            for (size_t y = 0; y < h; ++y) std::copy_n(pixels.as<float>() + ((i * channels + c) * height + y) * width, w, one.as<float>() + (c * h + y) * w);
        }
        out.push_back(inputs);
        out.back()["pixel_values"] = make_value(std::move(one));
    }
    return out;
}

} // namespace

GenerationOptions generation_defaults(const ModelContext & context) {
    GenerationOptions out = GenerationOptions::from_json(context.json("generation_config.json"));
    for (const auto * from : { &context.config(), find_object(context.config(), "text_config") }) {
        if (from && !out.eos_token_id) out.eos_token_id = GenerationOptions::from_json(*from).eos_token_id;
    }
    return out;
}

ValueMap run_encoder(const Model & model, const std::string & graph, const ValueMap & inputs) {
    ValueMap feeds;
    for (const auto & in : model.session(graph).inputs()) {
        auto it = inputs.find(in.name);
        // Names that differ from those of the processors
        if (it == inputs.end() && in.name == "grid_thw") it = inputs.find("image_grid_thw");
        if (it == inputs.end() && in.name == "pixel_position_ids") it = inputs.find("image_position_ids");
        if (it == inputs.end()) throw Error("the graph '" + graph + "' needs the input '" + in.name + "'");
        const ValuePtr & value = it->second;
        if (value->dtype() == in.dtype) {
            feeds[in.name] = value;
        } else if (value->dtype() == DType::f32) {
            feeds[in.name] = make_value(from_float(in, value->shape(), value->to_cpu().as<float>()));
        } else {
            feeds[in.name] = make_value(to_integers(in.dtype, value->shape(), to_whole(value->to_cpu(), in.name)));
        }
    }
    return model.run(graph, feeds);
}

Tensor features_of(const ValueMap & outputs, const char * name) {
    const auto it = outputs.find(name);
    if (it == outputs.end() && outputs.size() != 1) throw Error(std::string("the encoder returns no '") + name + "'");
    const Tensor out  = to_float(*(it == outputs.end() ? outputs.begin() : it)->second);
    const auto   size = out.shape().empty() ? 0 : out.shape().back();
    if (size <= 0) throw Error("the encoder returns no features");
    return view(out, { static_cast<int64_t>(out.count()) / size, size });
}

std::vector<int64_t> ids_of(const ValueMap & inputs) {
    const auto it = inputs.find("input_ids");
    if (it == inputs.end()) throw Error("the processor of the model returns no 'input_ids'");
    const Tensor ids = it->second->to_cpu();
    if (ids.shape().size() != 2 || ids.shape()[0] != 1) throw Error("the model takes one prompt at a time");
    return { ids.as<int64_t>(), ids.as<int64_t>() + ids.count() };
}

bool MultimodalModel::matches(const ModelContext & context) {
    return (context.has_graph("vision_encoder") || context.has_graph("audio_encoder")) && context.has_graph("embed_tokens") && context.has_graph("decoder_model_merged") &&
           !bool_or(context.config(), "is_encoder_decoder", false);
}

std::shared_ptr<Model> MultimodalModel::load(ModelContext & context) {
    std::map<std::string, std::string> graphs{ { "embed", "embed_tokens" }, { "decoder", "decoder_model_merged" } };
    if (context.has_graph("vision_encoder")) graphs["vision"] = "vision_encoder";
    if (context.has_graph("audio_encoder")) graphs["audio"] = "audio_encoder";
    SessionOptions session = context.options().session;
    if (session.last_position_of.empty()) session.last_position_of = "logits";
    return context.model(graphs, session);
}

MultimodalModel::MultimodalModel(ModelContext & context) : graphs_(load(context)), decoder_(graphs_, context.config()), defaults_(generation_defaults(context)) {
    image_token_ = find_integer(context.config(), { "image_token_index", "image_token_id" }).value_or(-1);
    audio_token_ = find_integer(context.config(), { "ignore_index", "audio_token_id", "audio_token_index" }).value_or(-1);
}

MultimodalModel::Prompt MultimodalModel::encode(const ValueMap & inputs, DecoderCache * cache) const {
    Prompt     out{ ids_of(inputs), {} };
    const auto has    = [&](const char * name) { return inputs.count(name) > 0; };
    const bool images = has("pixel_values"), audio = has("input_features") || has("audio_values");
    if (!images && !audio) return out; // the decoder makes the embeddings then
    if (images && !graphs_->has("vision")) throw Error("the model does not take images");
    if (audio && !graphs_->has("audio")) throw Error("the model does not take audio");

    Tensor seen, heard;
    if (images) {
        seen = encode_features(graphs_, "vision", "image_features", without_padding(graphs_->session("vision"), inputs), cache);

        // Processors of some older models leave it to the model to make room: there is one token for each image.
        const auto tokens = std::count(out.ids.begin(), out.ids.end(), image_token_), rows = static_cast<std::ptrdiff_t>(seen.shape()[0]);
        if (tokens && tokens == inputs.at("pixel_values")->shape()[0] && rows != tokens && rows % tokens == 0) {
            std::vector<int64_t> ids;
            for (const int64_t id : out.ids) ids.insert(ids.end(), id == image_token_ ? static_cast<size_t>(rows / tokens) : 1, id);
            out.ids = std::move(ids);
        }
    }
    if (audio) heard = encode_features(graphs_, "audio", "audio_features", { inputs }, cache);

    const auto count = static_cast<int64_t>(out.ids.size());
    out.context      = graphs_->run("embed", { { "input_ids", make_value(Tensor::from(DType::i64, { 1, count }, out.ids)) } });
    const auto embeds = out.context.find("inputs_embeds");
    if (embeds == out.context.end()) throw Error("the graph 'embed_tokens' has no output 'inputs_embeds'");
    const Tensor made = to_float(*embeds->second);
    Tensor       all  = Tensor::uninitialized(DType::f32, made.shape());
    std::memcpy(all.data(), made.data(), made.bytes());
    for (const Tensor * features : { &seen, &heard }) {
        if (features->shape().empty()) continue; // there are none of these
        if (features->shape()[1] != all.shape().back()) throw Error("the features of an encoder do not fit the embeddings of the text");
        place(all.as<float>(), out.ids, features == &seen ? image_token_ : audio_token_, *features, features == &seen ? "images" : "audio");
    }
    const auto & decoder = graphs_->session("decoder").inputs();
    const auto   input   = std::find_if(decoder.begin(), decoder.end(), [](const auto & in) { return in.name == "inputs_embeds"; });
    if (input == decoder.end()) throw Error("the decoder has no input 'inputs_embeds'");
    embeds->second = make_value(input->dtype == DType::f32 ? all : from_float(*input, all.shape(), all.as<float>()));
    if (auto places = positions(out.ids, inputs)) out.context["position_ids"] = std::move(places);
    return out;
}

} // namespace transformers
