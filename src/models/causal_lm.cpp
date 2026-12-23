#include "core/register.h"
#include "models/common/litertlm_npu_decoder.h"
#include "models/common/litertlm_token_embedder.h"
#include "transformers/models.h"
#include "utils/json.h"

// Language models that have a decoder with a cache. The graph says what it needs, so this is for all of them.
namespace transformers {

namespace {

class CausalLM final : public CausalLanguageModel {
public:
    explicit CausalLM(ModelContext & context) : decoder_(load(context), context.config()) {
        defaults_ = GenerationOptions::from_json(context.json("generation_config.json"));
        if (!defaults_.eos_token_id) defaults_.eos_token_id = GenerationOptions::from_json(context.config()).eos_token_id;
    }

    const Decoder &           decoder() const override { return decoder_; }
    const GenerationOptions & defaults() const override { return defaults_; }

private:
    static std::shared_ptr<Model> load(ModelContext & context) {
        const std::string graph = context.has_graph("model") ? "model" : "decoder_model_merged";
        std::map<std::string, std::string> graphs{ { "decoder", graph } };
        if (context.has_graph("embed_tokens")) graphs["embed"] = "embed_tokens";
        SessionOptions session = context.options().session;
        if (session.last_position_of.empty()) session.last_position_of = "logits";
        // LiteRT-LM only reads a table to embed. It can have more than 1 GB, and an accelerator would first copy all of it.
        const bool     table  = graphs.count("embed") && context.backend().graph_extension() == ".tflite";
        SessionOptions on_cpu = session;
        on_cpu.providers.clear();
        if (table) graphs.erase("embed");
        const auto model = context.model(graphs, session);
        if (!table) return model;
        // A graph for each kind of embedding, which takes one token
        std::map<std::string, std::string> embedders{ { "embeddings", "embed_tokens" } };
        if (context.has_graph("per_layer_embedder")) embedders["per_layer_embeddings"] = "per_layer_embedder";
        std::map<std::string, std::string> parts;
        for (const auto & e : embedders) parts[e.second] = e.second;
        std::shared_ptr<Session> decoder(model, &model->session("decoder"));
        if (context.has_graph("aux")) {
            const auto aux = context.model({ { "aux", "aux" } }, on_cpu);
            decoder        = make_npu_decoder(std::move(decoder), std::shared_ptr<Session>(aux, &aux->session("aux")));
        }
        return std::make_shared<Model>(std::map<std::string, std::shared_ptr<Session>>{
            { "decoder", decoder },
            { "embed", make_token_embedder(context.model(parts, on_cpu), embedders) },
        }, model->identity());
    }

    Decoder           decoder_;
    GenerationOptions defaults_;
};

} // namespace

TFCPP_REGISTER(causal_lm) {
    registry.add<CausalLanguageModel>({
        "causal language model",
        [](const ModelContext & c) {
            if (bool_or(c.config(), "is_encoder_decoder", false)) return false;
            const bool named = c.has_architecture("ForCausalLM") || c.has_architecture("LMHeadModel") || c.has_architecture("ForConditionalGeneration");
            return named && (c.has_graph("model") || c.has_graph("decoder_model_merged"));
        },
        [](ModelContext & c) { return std::make_unique<CausalLM>(c); },
    });
}

} // namespace transformers
