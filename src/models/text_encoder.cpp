#include "core/register.h"
#include "models/common/single_graph.h"
#include "transformers/models.h"
#include "utils/json.h"

// Models with one graph that reads whole texts, such as BERT.
namespace transformers {

namespace {

class Encoder final : public TextModel {
public:
    explicit Encoder(ModelContext & context) : graph_(context) {}
    Tensor hidden_states(const ValueMap & tokens) override {
        const ValueMap out    = graph_.run(tokens);
        Tensor         states = SingleGraph::find(out, { "last_hidden_state", "logits", "token_embeddings" });
        if (!states.shape().empty()) return states;
        // Some graphs do the pooling themselves.
        if (out.size() == 1 && out.count("pooler_output")) return out.at("pooler_output")->to_cpu();
        return SingleGraph::get(out, { "last_hidden_state", "sentence_embedding" });
    }

private:
    SingleGraph graph_;
};

class Classifier final : public SequenceClassificationModel {
public:
    explicit Classifier(ModelContext & context) : graph_(context) {}
    Tensor logits(const ValueMap & tokens) override { return graph_.run(tokens, { "logits" }); }

private:
    SingleGraph graph_;
};

class TokenClassifier final : public TokenClassificationModel {
public:
    explicit TokenClassifier(ModelContext & context) : graph_(context) {}
    Tensor logits(const ValueMap & tokens) override { return graph_.run(tokens, { "logits" }); }

private:
    SingleGraph graph_;
};

class QuestionAnswerer final : public QuestionAnsweringModel {
public:
    explicit QuestionAnswerer(ModelContext & context) : graph_(context) {}
    Logits logits(const ValueMap & tokens) override {
        const ValueMap outputs = graph_.run(tokens);
        return { SingleGraph::get(outputs, { "start_logits" }), SingleGraph::get(outputs, { "end_logits" }) };
    }

private:
    SingleGraph graph_;
};

class MaskedLM final : public MaskedLanguageModel {
public:
    explicit MaskedLM(ModelContext & context) : graph_(context) {}
    Tensor logits(const ValueMap & tokens) override { return graph_.run(tokens, { "logits" }); }

private:
    SingleGraph graph_;
};

template <class Kind, class Class> Implementation<Kind> by_architecture(const char * suffix) {
    return {
        suffix,
        [suffix](const ModelContext & c) { return c.has_architecture(suffix) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<Class>(c); },
    };
}

} // namespace

TFCPP_REGISTER(text_encoder_models) {
    registry.add<TextModel>({
        "text encoder",
        [](const ModelContext & c) { return c.source().contains("tokenizer.json") && !bool_or(c.config(), "is_encoder_decoder", false); },
        [](ModelContext & c) { return std::make_unique<Encoder>(c); },
    });
    registry.add(by_architecture<SequenceClassificationModel, Classifier>("ForSequenceClassification"));
    registry.add(by_architecture<TokenClassificationModel, TokenClassifier>("ForTokenClassification"));
    registry.add(by_architecture<QuestionAnsweringModel, QuestionAnswerer>("ForQuestionAnswering"));
    registry.add(by_architecture<MaskedLanguageModel, MaskedLM>("ForMaskedLM"));
}

} // namespace transformers
