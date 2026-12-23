#include "models/common/encoder_decoder.h"

#include "transformers/error.h"
#include "utils/json.h"

namespace transformers {

EncoderDecoder::EncoderDecoder(ModelContext & context, std::map<std::string, std::string> more) : graphs_(load(context, std::move(more))), decoder_(graphs_, context.config()) {
    const auto & config     = context.config();
    const auto * text       = find_object(config, "decoder");
    if (!text) text = find_object(config, "text_config");
    const auto   generation = context.json("generation_config.json");
    defaults_               = GenerationOptions::from_json(generation.empty() ? config : generation);
    for (const auto * from : { &config, text }) {
        if (from && !defaults_.eos_token_id) defaults_.eos_token_id = GenerationOptions::from_json(*from).eos_token_id;
    }
    std::optional<int64_t> start;
    for (const char * key : { "decoder_start_token_id", "bos_token_id" }) {
        for (const auto * from : { &generation, &config, text }) {
            if (from && !start) start = find_integer(*from, { key });
        }
    }
    if (!start) throw Error("the model does not say which token its decoder begins with");
    start_ = *start;
}

std::shared_ptr<Model> EncoderDecoder::load(ModelContext & context, std::map<std::string, std::string> graphs) {
    SessionOptions session = context.options().session;
    if (session.last_position_of.empty()) session.last_position_of = "logits";
    graphs["encoder"] = "encoder_model";
    graphs["decoder"] = "decoder_model_merged";
    return context.model(graphs, session);
}

ValueMap EncoderDecoder::encode(const ValueMap & inputs) const {
    const ValueMap out = graphs_->run("encoder", inputs);
    ValueMap       context;
    for (const char * name : { "last_hidden_state", "encoder_hidden_states" }) {
        if (const auto it = out.find(name); it != out.end()) context["encoder_hidden_states"] = it->second;
    }
    if (context.empty()) throw Error("the encoder returns no hidden states");
    if (const auto it = inputs.find("attention_mask"); it != inputs.end()) context["encoder_attention_mask"] = it->second;
    return context;
}

} // namespace transformers
