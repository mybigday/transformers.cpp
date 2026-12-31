#include "offline_transducer.h"

#include "check_speech_options.h"
#include "speech_language.h"
#include "math/kernels.h"
#include "transformers/error.h"
#include "utils/string.h"
#include "utils/tensor_conversion.h"

#include <algorithm>
#include <optional>

namespace transformers {

namespace {

std::string plain(const std::string & code) { return lowercase_ascii(replace_text(code, "_", "-")); }
std::string base_of(const std::string & code) { return code.substr(0, code.find('-')); }

bool has_input(const Session & graph, const char * name) {
    return std::any_of(graph.inputs().begin(), graph.inputs().end(), [&](const ValueInfo & i) { return i.name == name; });
}

} // namespace

OfflineTransducer::OfflineTransducer(ModelContext & context) : name_(context.model_type()), graphs_(load_transducer(context)) {
    const auto & c = context.config();
    try {
        languages_ = c.at("languages").get<std::vector<std::string>>();
        default_   = c.value("default_language", languages_.size() == 1 ? languages_[0] : std::string());
        context_   = c.at("context_size").get<size_t>();
        blank_     = c.value("blank_token_id", int64_t(0));
        durations_ = c.value("durations", std::vector<size_t>());
        most_      = c.at("max_symbols_per_step").get<size_t>();
        shortest_  = c.at("min_input_frames").get<int64_t>();
        longest_   = c.at("max_input_frames").get<int64_t>();
    } catch (const nlohmann::json::exception & e) {
        throw Error("config.json is not that of a model of the type " + name_ + ": " + e.what());
    }
    const bool can_go_on = durations_.empty() || std::any_of(durations_.begin(), durations_.end(), [](size_t d) { return d > 0; });
    if (languages_.empty() || context_ == 0 || most_ == 0 || !can_go_on) throw Error("config.json is not that of a model of the type " + name_);
}

// Which of the languages is meant by a code or a name. "en-US" is "en", and "zh" the first of "zh-Hans" and
// "zh-Hant", but "zh-TW" is neither of them.
size_t OfflineTransducer::language_of(const std::string & wanted) const {
    const auto find = [&](const std::string & code, auto && key) -> std::optional<size_t> {
        const auto it = std::find_if(languages_.begin(), languages_.end(), [&](const std::string & l) { return key(l) == code; });
        return it == languages_.end() ? std::nullopt : std::optional<size_t>(it - languages_.begin());
    };
    const std::string code = plain(wanted);
    if (const auto same = find(code, plain)) return *same;
    if (const auto general = find(base_of(code), plain)) return *general;
    if (!code.empty() && code.find('-') == std::string::npos) {
        std::string known = code;
        try {
            known = speech_language(wanted);
        } catch (const Error &) { // it can still be one that only this model has
        }
        if (const auto first = find(known, base_of)) return *first;
    }
    std::string all;
    for (const auto & l : languages_) add_to_list(all, l);
    throw Error(wanted.empty() ? "the model has to be told the language, which is one of: " + all : "the model does not know the language '" + wanted + "', only: " + all);
}

// Long audio is encoded in windows, but decoded as one: the search does not notice where they meet.
class OfflineTransducer::Search final : public Stream {
public:
    Search(const OfflineTransducer & model, size_t language)
        : model_(model), language_(language), encoder_(model.graphs_.encoder->session("encoder").bind()), decoder_(model.graphs_.search->session("decoder").bind()),
          joint_(model.graphs_.search->session("joint").bind()), before_(model.context_, model.blank_) {
        const Session & encoder = model.graphs_.encoder->session("encoder"), & decoder = model.graphs_.search->session("decoder"), & joint = model.graphs_.search->session("joint");
        for (const auto & [graph, binding] : { std::pair{ &encoder, encoder_.get() }, { &decoder, decoder_.get() }, { &joint, joint_.get() } }) {
            if (has_input(*graph, "language")) binding->input("language", make_value(to_integers(graph->input_info("language").dtype, { 1 }, { static_cast<int64_t>(language) })));
        }
        encoder_->output("last_hidden_state", Place::cpu);
        ids_  = decoder.input_info("input_ids").dtype;
        rank_ = joint.input_info("encoder_hidden_states").shape.size();
        lstm_ = has_input(decoder, "past_state.h");
        for (const auto & [past, present] : kStates) {
            if (!lstm_) break;
            decoder_->input(past, make_value(Tensor(decoder.input_info(past).dtype, decoder.input_info(past).shape)));
            decoder_->output(present, Place::device);
        }
        decoder_->output("decoder_hidden_states", Place::device);
        joint_->output("token_logits", Place::cpu);
        if (!model.durations_.empty()) joint_->output("duration_logits", Place::cpu);
        predict();
    }

    std::string language() const override { return model_.languages_[language_]; }

    size_t encode(const ValueMap & features) override {
        const auto &  input  = features.at("input_features");
        const int64_t frames = input->shape().at(1);
        if (frames < model_.shortest_) return 0; // too short for a word
        if (frames > model_.longest_) throw Error("the model hears " + std::to_string(model_.longest_) + " frames of the features at a time, not " + std::to_string(frames) + ": chunk_length_s must be less");
        encoder_->input("input_features", input);
        encoder_->run();
        hidden_ = to_float(*encoder_->value("last_hidden_state"));
        return static_cast<size_t>(hidden_.shape().at(1));
    }

    void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
        size_t t = begin + skip_;
        while (t < end) {
            joint_->input("encoder_hidden_states", row_of(hidden_, t, rank_));
            joint_->run();
            const Tensor scores   = to_float(*joint_->value("token_logits"));
            const auto   id       = static_cast<int64_t>(math::available_kernels().front()->argmax(scores.as<float>(), scores.count()));
            const bool   blank    = id == model_.blank_;
            size_t       duration = frames_to_go(blank);
            if (!blank) {
                tokens.push_back({ id, clock.at(t), clock.at(t + std::max<size_t>(1, duration)) });
                before_.erase(before_.begin());
                before_.push_back(id);
                for (const auto & [past, present] : kStates) {
                    if (lstm_) decoder_->input(past, decoder_->value(present));
                }
                predict();
                if (duration == 0 && ++made_ >= model_.most_) duration = 1;
            }
            if (duration > 0) made_ = 0;
            t += duration;
        }
        skip_ = t - end;
    }

private:
    static constexpr std::pair<const char *, const char *> kStates[] = { { "past_state.h", "present_state.h" }, { "past_state.c", "present_state.c" } };

    // The best of the durations. A blank always goes on, so it has the best of those that do.
    size_t frames_to_go(bool blank) const {
        const auto & durations = model_.durations_;
        if (durations.empty()) return blank ? 1 : 0;
        const Tensor steps = to_float(*joint_->value("duration_logits"));
        if (steps.count() != durations.size()) throw Error("the model does not return a score for each of its durations");
        size_t best = durations.size();
        for (size_t i = 0; i < durations.size(); ++i) {
            if (blank && durations[i] == 0) continue;
            if (best == durations.size() || steps.as<float>()[i] > steps.as<float>()[best]) best = i;
        }
        return durations.at(best);
    }

    void predict() {
        decoder_->input("input_ids", make_value(to_integers(ids_, { 1, static_cast<int64_t>(before_.size()) }, before_)));
        decoder_->run();
        joint_->input("decoder_hidden_states", decoder_->value("decoder_hidden_states"));
    }

    const OfflineTransducer & model_;
    size_t                    language_;
    std::unique_ptr<Binding>  encoder_, decoder_, joint_;
    DType                     ids_  = DType::undefined;
    size_t                    rank_ = 0;
    bool                      lstm_ = false;
    std::vector<int64_t>      before_; // the tokens that the decoder sees
    Tensor                    hidden_;
    size_t                    skip_ = 0, made_ = 0; // frames that the last token covers of what comes next, and tokens in this frame
};

std::unique_ptr<AlignedSpeechModel::Stream> OfflineTransducer::begin(const AutomaticSpeechRecognition::Options & options) {
    check_only_transcribes(options, name_, true);
    return std::make_unique<Search>(*this, language_of(options.language.empty() ? default_ : options.language));
}

} // namespace transformers
