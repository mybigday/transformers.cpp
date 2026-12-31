#include "offline_transducer.h"

#include "check_speech_options.h"
#include "speech_language.h"
#include "math/kernels.h"
#include "transformers/error.h"
#include "utils/string.h"
#include "utils/tensor_conversion.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_map>

namespace transformers {

namespace {

std::string plain(const std::string & code) { return lowercase_ascii(replace_text(code, "_", "-")); }
std::string base_of(const std::string & code) { return code.substr(0, code.find('-')); }

bool has_input(const Session & graph, const char * name) {
    return std::any_of(graph.inputs().begin(), graph.inputs().end(), [&](const ValueInfo & i) { return i.name == name; });
}

} // namespace

OfflineTransducer::OfflineTransducer(ModelContext & context) : name_(context.model_type()), tokenizer_(context.tokenizer()), graphs_(load_transducer(context)) {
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

// Splits a text into as few tokens as possible, and of those ways takes the one with the most frequent tokens, which have
// the lowest ids. The tokenizer cannot do it: languages have tokens of their own with the same text.
Hotwords::Ids OfflineTransducer::tokens_of(const std::string & text, const std::vector<bool> & allowed) const {
    std::unordered_map<std::string, int64_t> ids;
    size_t                                   longest = 0;
    for (size_t i = 0; i < allowed.size(); ++i) {
        const auto        id    = static_cast<int64_t>(i);
        const std::string piece = tokenizer_->id_to_token(id);
        if (!allowed[i] || id == blank_ || piece.empty() || tokenizer_->is_special(id)) continue;
        ids.emplace(piece, id); // the first one stays
        longest = std::max(longest, piece.size());
    }
    struct Way {
        size_t  count = std::numeric_limits<size_t>::max(), begin = 0;
        int64_t sum = 0, id = 0;
    };
    const std::string all = replace_text(text, " ", "\u2581");
    std::vector<Way>  ways(all.size() + 1);
    ways[0].count = 0;
    for (size_t begin = 0; begin < all.size(); ++begin) {
        if (ways[begin].count == std::numeric_limits<size_t>::max()) continue;
        for (size_t n = 1; n <= std::min(longest, all.size() - begin); ++n) {
            const auto it = ids.find(all.substr(begin, n));
            if (it == ids.end()) continue;
            const Way way{ ways[begin].count + 1, begin, ways[begin].sum + it->second, it->second };
            Way &     best = ways[begin + n];
            if (way.count < best.count || (way.count == best.count && way.sum < best.sum)) best = way;
        }
    }
    Hotwords::Ids out;
    if (ways.back().count == std::numeric_limits<size_t>::max()) return out;
    for (size_t end = all.size(); end > 0; end = ways[end].begin) out.push_back(ways[end].id);
    std::reverse(out.begin(), out.end());
    return out;
}

// Long audio is encoded in windows, but decoded as one: the search does not notice where they meet.
class OfflineTransducer::Search final : public Stream {
public:
    Search(const OfflineTransducer & model, size_t language, const AutomaticSpeechRecognition::Options & options)
        : model_(model), language_(language), encoder_(model.graphs_.encoder->session("encoder").bind()), graphs_(*model.graphs_.search, {}, static_cast<int64_t>(language)), text_(graphs_.begin(model.context_, model.blank_)) {
        const Session & encoder = model.graphs_.encoder->session("encoder");
        if (has_input(encoder, "language")) encoder_->input("language", make_value(to_integers(encoder.input_info("language").dtype, { 1 }, { static_cast<int64_t>(language) })));
        encoder_->output("last_hidden_state", Place::cpu);

        TransducerBeamSearch::Options search;
        search.blank     = model.blank_;
        search.durations = model.durations_;
        search.most      = model.most_;
        if (!options.hotwords.empty()) {
            const auto allowed = graphs_.allowed(*text_);
            search.hotwords    = make_hotwords(options, [&](const std::string & text) { return model.tokens_of(text, allowed); });
        }
        beams_ = make_beam_search(options, graphs_, text_, std::move(search));
    }

    std::string language() const override { return model_.languages_[language_]; }

    size_t encode(const ValueMap & features) override {
        const auto &  input  = features.at("input_features");
        const int64_t frames = input->shape().at(1);
        if (frames < model_.shortest_) return 0; // too short for a word
        if (frames > model_.longest_) throw Error("the model hears " + std::to_string(model_.longest_) + " frames of the features at a time, not " + std::to_string(frames) + ": chunk_length_s must be less");
        encoder_->input("input_features", input);
        encoder_->run();
        const Tensor hidden = to_float(*encoder_->value("last_hidden_state"));
        graphs_.hear(hidden);
        return static_cast<size_t>(hidden.shape().at(1));
    }

    void decode(size_t begin, size_t end, const Clock & clock, std::vector<Token> & tokens) override {
        if (beams_) return beams_->decode(begin, end, clock, tokens);
        size_t t = begin + skip_;
        while (t < end) {
            graphs_.score(t, *text_, scores_);
            const auto id       = static_cast<int64_t>(math::available_kernels().front()->argmax(scores_.tokens.data(), scores_.tokens.size()));
            const bool blank    = id == model_.blank_;
            size_t     duration = frames_to_go(blank);
            if (!blank) {
                tokens.push_back({ id, clock.at(t), clock.at(t + std::max<size_t>(1, duration)) });
                text_ = graphs_.after(*text_, id);
                if (duration == 0 && ++made_ >= model_.most_) duration = 1;
            }
            if (duration > 0) made_ = 0;
            t += duration;
        }
        skip_ = t - end;
    }

    void finish(std::vector<Token> & tokens) override {
        if (beams_) beams_->finish(tokens);
    }

private:
    // The best of the durations. A blank always goes on, so it has the best of those that do.
    size_t frames_to_go(bool blank) const {
        const auto & durations = model_.durations_;
        const auto & scores    = scores_.durations;
        if (durations.empty()) return blank ? 1 : 0;
        if (scores.size() != durations.size()) throw Error("the model does not return a score for each of its durations");
        size_t best = durations.size();
        for (size_t i = 0; i < durations.size(); ++i) {
            if (blank && durations[i] == 0) continue;
            if (best == durations.size() || scores[i] > scores[best]) best = i;
        }
        return durations.at(best);
    }

    const OfflineTransducer &             model_;
    size_t                                language_;
    std::unique_ptr<Binding>              encoder_;
    TransducerSearch                      graphs_;
    TransducerSteps::PredictionPtr        text_;
    TransducerSteps::Scores               scores_;
    std::unique_ptr<TransducerBeamSearch> beams_;            // null: always the most likely token
    size_t                                skip_ = 0, made_ = 0; // frames that the last token covers of what comes next, and tokens in this frame
};

std::unique_ptr<AlignedSpeechModel::Stream> OfflineTransducer::begin(const AutomaticSpeechRecognition::Options & options) {
    check_only_transcribes(options, name_, true);
    return std::make_unique<Search>(*this, language_of(options.language.empty() ? default_ : options.language), options);
}

} // namespace transformers
