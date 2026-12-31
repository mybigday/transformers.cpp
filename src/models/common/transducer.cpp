#include "transducer.h"

#include "transformers/error.h"
#include "utils/tensor_conversion.h"

#include <algorithm>

namespace transformers {

namespace {

constexpr std::pair<const char *, const char *> kStates[] = { { "past_state.h", "present_state.h" }, { "past_state.c", "present_state.c" } };

bool has(const std::vector<ValueInfo> & values, const std::string & name) {
    return std::any_of(values.begin(), values.end(), [&](const ValueInfo & i) { return i.name == name; });
}

void read(const Value & value, std::vector<float> & out) {
    const Tensor x = to_float(value);
    out.assign(x.as<float>(), x.as<float>() + x.count());
}

} // namespace

Transducer load_transducer(ModelContext & context, int encoder_threads) {
    // The decoder and the joint graph compute one small vector for each token or frame. Waking other threads up takes
    // longer than that, and they would take the processor from the encoder while they wait for more work.
    SessionOptions small   = context.options().session;
    small.intra_op_threads = 1;
    SessionOptions encoder = context.options().session;
    if (encoder.intra_op_threads == 0) encoder.intra_op_threads = encoder_threads;
    return { context.model({ { "encoder", "encoder_model" } }, encoder), context.model({ { "decoder", "decoder_model" }, { "joint", "joint_model" } }, small) };
}

ValuePtr row_of(const Tensor & from, size_t row, size_t rank) {
    Shape shape(rank, 1);
    shape.back() = from.shape().back();
    return make_value(view(from, shape, row * static_cast<size_t>(shape.back())));
}

TransducerSearch::TransducerSearch(const Model & graphs, const Names & names, int64_t language, Shape state) : names_(names) {
    Session & decoder = graphs.session("decoder"), & joint = graphs.session("joint");
    decoder_       = decoder.bind();
    joint_         = joint.bind();
    ids_           = decoder.input_info(names.ids).dtype;
    heard_         = joint.input_info(names.heard).shape;
    has_durations_ = has(joint.outputs(), names.durations);
    for (const auto & [graph, binding] : { std::pair{ &decoder, decoder_.get() }, { &joint, joint_.get() } }) {
        if (has(graph->inputs(), "language")) binding->input("language", make_value(to_integers(graph->input_info("language").dtype, { 1 }, { language })));
    }
    for (const auto & [past, present] : kStates) {
        if (!has(decoder.inputs(), past)) break;
        const ValueInfo & info = decoder.input_info(past);
        zeros_.push_back(make_value(Tensor(info.dtype, state.empty() ? info.shape : state)));
        decoder_->output(present, Place::device);
    }
    decoder_->output(names.predicted, Place::device);
    joint_->output(names.tokens, Place::cpu);
    if (has_durations_) joint_->output(names.durations, Place::cpu);
}

TransducerSearch::PredictionPtr TransducerSearch::predict(std::vector<int64_t> before, const std::vector<ValuePtr> & state) {
    decoder_->input(names_.ids, make_value(to_integers(ids_, { 1, static_cast<int64_t>(before.size()) }, before)));
    for (size_t i = 0; i < state.size(); ++i) decoder_->input(kStates[i].first, state[i]);
    decoder_->run();
    auto out    = std::make_shared<Prediction>();
    out->before = std::move(before);
    out->hidden = decoder_->value(names_.predicted);
    for (size_t i = 0; i < state.size(); ++i) out->state.push_back(decoder_->value(kStates[i].second));
    return out;
}

TransducerSearch::PredictionPtr TransducerSearch::begin(size_t context, int64_t blank) { return predict(std::vector<int64_t>(context, blank), zeros_); }

TransducerSearch::PredictionPtr TransducerSearch::after(const Prediction & text, int64_t token) {
    std::vector<int64_t> before(text.before.begin() + 1, text.before.end());
    before.push_back(token);
    return predict(std::move(before), text.state);
}

void TransducerSearch::score(size_t frame, const Prediction & text, Scores & out) {
    joint_->input(names_.heard, row_of(hidden_, frame, heard_.size()));
    joint_->input(names_.text, text.hidden);
    joint_->run();
    read(*joint_->value(names_.tokens), out.tokens);
    if (has_durations_) read(*joint_->value(names_.durations), out.durations);
}

std::vector<bool> TransducerSearch::allowed(const Prediction & text) {
    constexpr float kNever = -9999;
    if (heard_.empty() || heard_.back() <= 0) throw Error("the joint graph does not say how large a frame is");
    hear(Tensor(DType::f32, { 1, 1, heard_.back() }));
    Scores scores;
    score(0, text, scores);
    std::vector<bool> out;
    for (const float x : scores.tokens) out.push_back(x > kNever);
    return out;
}

std::unique_ptr<TransducerBeamSearch> make_beam_search(const AutomaticSpeechRecognition::Options & options, TransducerSteps & steps, TransducerSteps::PredictionPtr start, TransducerBeamSearch::Options search) {
    const bool words = !options.hotwords.empty();
    search.beams     = options.num_beams.value_or(words ? 4 : 1);
    if (search.beams > 1) return std::make_unique<TransducerBeamSearch>(steps, std::move(search), std::move(start));
    if (words) throw Error("hotwords need a beam search for this model, so num_beams must be more than 1");
    return nullptr;
}

} // namespace transformers
