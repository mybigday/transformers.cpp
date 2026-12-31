#include "models/common/speech_language.h"
#include "models/common/check_speech_options.h"
#include "models/common/hotwords.h"
#include "core/register.h"
#include "math/ctc_alignment.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/json.h"
#include "utils/string.h"
#include "utils/tensor_conversion.h"

#include <algorithm>
#include <map>

namespace transformers {

namespace {

// Cohere Transcribe and Cohere Transcribe 2, which also finds out the language, and when each word was said.
class CohereAsr final : public SpeechSeq2SeqModel {
public:
    explicit CohereAsr(ModelContext & context)
        : tokenizer_(context.tokenizer()), graphs_(load(context)), decoder_(graphs_, decoder_config(context.config())), settings_(context.json("processor_config.json")) {
        defaults_ = GenerationOptions::from_json(context.json("generation_config.json")).with_defaults(GenerationOptions::from_json(context.config()));
        const auto & features = context.processor()->feature_extractor();
        const auto & c        = features.config();
        rate_                 = features.sampling_rate();
        hop_                  = c.value("hop_length", 160);
        window_               = static_cast<size_t>(c.value("max_audio_clip_s", 35.0) * rate_);
        quiet_                = static_cast<size_t>(c.value("overlap_chunk_second", 5.0) * rate_);
        if (!settings_.contains("prompt_template")) {
            settings_["prompt_template"] = { "▁", "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", "<|{language}|>", "<|{language}|>", "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>" };
            settings_["prompt_slots"]    = { { "language", { { "default", "en" } } } };
        }
        const auto & outputs = graphs_->session("encoder").outputs();
        const auto   has     = [&](const char * name) { return std::any_of(outputs.begin(), outputs.end(), [&](const auto & out) { return out.name == name; }); };
        if (has("word_timestamp_logits") && has("word_boundary_logits") && context.source().contains("alignment_tokenizer/tokenizer.json")) aligner_ = load_tokenizer(context.source(), "alignment_tokenizer");
    }

    size_t window() const override { return window_; }
    size_t quiet_search() const override { return quiet_; }
    bool   has_word_times() const override { return aligner_ != nullptr; }

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override {
        check_only_transcribes(options, "Cohere Transcribe", true);
        const std::string language = options.language.empty() ? "" : speech_language(options.language);
        return std::make_unique<Generation>(*this, options, language);
    }

private:
    class Generation final : public Stream {
    public:
        Generation(const CohereAsr & model, const AutomaticSpeechRecognition::Options & options, const std::string & language)
            : model_(model), options_(options.with_defaults(model.defaults_)), prompt_(model.prompt(language)), language_(language), words_(options.timestamps != AutomaticSpeechRecognition::Timestamps::none) {
            add_hotwords(options_, options, model.tokenizer_);
        }

        std::vector<Token> generate(const ValueMap & features, size_t, const OnTokens & on_tokens) override {
            // The frames that are only padding
            Tensor     input = features.at("input_features")->to_cpu();
            const auto mask  = features.find("attention_mask");
            if (mask != features.end()) {
                const Tensor         m    = mask->second->to_cpu();
                const std::ptrdiff_t used = std::count(m.as<int64_t>(), m.as<int64_t>() + m.count(), int64_t(1));
                input                     = view(input, { 1, used, input.shape().at(2) });
            }
            std::vector<std::string> wanted{ "last_hidden_state" };
            if (words_) wanted.insert(wanted.end(), { "word_timestamp_logits", "word_boundary_logits" });
            const ValueMap encoded = model_.graphs_->run("encoder", { { "input_features", make_value(input) } }, wanted);

            const ValueMap context{ { "encoder_hidden_states", encoded.at("last_hidden_state") } };
            const auto     result = transformers::generate(model_.decoder_, { prompt_ }, options_, [&](size_t, int64_t id) {
                return on_tokens({ id }) ? std::nullopt : std::optional<FinishReason>(FinishReason::cancelled);
            }, model_.tokenizer_, nullptr, context).at(0);
            if (result.finish != FinishReason::stop) finish_ = result.finish;
            std::vector<Token> out;
            for (const int64_t id : result.ids) out.push_back({ id, std::nullopt });
            if (words_) model_.add_times(out, to_float(*encoded.at("word_timestamp_logits")), to_float(*encoded.at("word_boundary_logits")), language_);
            return out;
        }

        std::string  language() const override { return language_; }
        FinishReason finish() const override { return finish_; }

    private:
        const CohereAsr &    model_;
        GenerationOptions    options_;
        std::vector<int64_t> prompt_;
        std::string          language_;
        bool                 words_;
        FinishReason         finish_ = FinishReason::stop;
    };

    static std::shared_ptr<Model> load(ModelContext & context) {
        SessionOptions session = context.options().session;
        if (session.last_position_of.empty()) session.last_position_of = "logits";
        return context.model({ { "encoder", "encoder_model" }, { "decoder", "decoder_model_merged" } }, session);
    }

    static const nlohmann::json & decoder_config(const nlohmann::json & config) {
        const auto * own = find_object(config, "decoder_config");
        return own ? *own : config;
    }

    // The tokens before the text. The template has slots such as "<|{language}|>".
    std::vector<int64_t> prompt(const std::string & language) const {
        std::vector<int64_t> out;
        for (const auto & part : settings_.at("prompt_template")) {
            std::string token = part;
            const auto  open = token.find('{'), close = token.find('}');
            if (open != std::string::npos && close != std::string::npos && open < close) {
                const std::string name  = token.substr(open + 1, close - open - 1);
                const auto &      slot  = settings_.at("prompt_slots").at(name);
                std::string       value = name == "language" ? language : "";
                if (value.empty()) value = string_or(slot, "default");
                if (value.empty()) value = string_or(slot, "auto");
                const auto values = slot.find("values");
                if (name == "language" && !language.empty() && values != slot.end() && std::find(values->begin(), values->end(), language) == values->end()) throw Error("the model does not know the language '" + language + "'");
                token.replace(open, close - open + 1, value);
            }
            const auto id = tokenizer_->token_to_id(token);
            if (!id) throw Error(token == "<|" + language + "|>" ? "the model does not know the language '" + language + "'" : "the tokenizer has no token '" + token + "'");
            out.push_back(*id);
        }
        return out;
    }

    // Gives each token the time of its word. A tokenizer of its own spells the words for the alignment.
    void add_times(std::vector<Token> & tokens, const Tensor & scores, const Tensor & boundaries, const std::string & language) const {
        std::vector<std::pair<size_t, size_t>> words; // tokens
        std::vector<int64_t>                   all;
        for (const auto & t : tokens) all.push_back(t.id);
        const bool spaces = has_spaces(language, tokenizer_->decode(all));
        for (size_t i = 0; i < tokens.size(); ++i) {
            const std::string text = tokenizer_->id_to_token(tokens[i].id);
            if (words.empty() || !spaces || starts_with(text, "▁")) words.push_back({ i, i });
            words.back().second = i + 1;
        }
        const int64_t                blank = aligner_->token_to_id(settings_.value("word_start_token", "▁")).value_or(0);
        std::vector<int64_t>         classes{ blank };
        std::map<int64_t, size_t>    index{ { blank, 0 } };
        std::vector<size_t>          labels;
        std::vector<std::pair<size_t, size_t>> spelled; // the labels of each word
        const auto add = [&](size_t begin, size_t end) {
            std::vector<int64_t> ids;
            for (size_t i = begin; i < end; ++i) ids.push_back(tokens[i].id);
            EncodeOptions plain;
            plain.add_special_tokens = false;
            const size_t before      = labels.size();
            for (const int64_t id : aligner_->encode(trim(tokenizer_->decode(ids)), std::nullopt, plain).ids) {
                if (id == blank) continue;
                const auto found = index.emplace(id, classes.size());
                if (found.second) classes.push_back(id);
                labels.push_back(found.first->second);
            }
            spelled.push_back({ before, labels.size() });
        };
        for (const auto & w : words) add(w.first, w.second);

        const auto frames = static_cast<size_t>(scores.shape().at(1)), vocabulary = static_cast<size_t>(scores.shape().at(2)), ends = static_cast<size_t>(boundaries.shape().at(1));
        for (const int64_t c : classes) {
            if (c < 0 || static_cast<size_t>(c) >= vocabulary) throw Error("the tokenizer for the times of words does not fit the model");
        }
        // Fast speech can have more labels than frames; then each frame counts twice.
        std::vector<math::Span> spans;
        double                  step = settings_.value("subsampling_factor", 8.0);
        for (size_t times = 1; spans.empty() && times <= 2 && !labels.empty(); ++times) {
            std::vector<float> used(frames * times * classes.size());
            for (size_t t = 0; t < frames * times; ++t) {
                for (size_t c = 0; c < classes.size(); ++c) used[t * classes.size() + c] = scores.as<float>()[t / times * vocabulary + static_cast<size_t>(classes[c])];
            }
            spans = math::ctc_align(used.data(), frames * times, classes.size(), labels);
            if (!spans.empty()) step /= static_cast<double>(times);
        }
        if (spans.empty()) return; // the text cannot be what was said in so little time

        std::vector<double> positions;
        for (const auto & s : spelled) {
            if (s.first == s.second) continue;
            positions.push_back(std::min(static_cast<double>(ends), static_cast<double>(spans[s.first].begin) * step));
            positions.push_back(std::min(static_cast<double>(ends), static_cast<double>(spans[s.second - 1].end) * step));
        }
        math::BoundaryOptions options;
        options.window       = settings_.value("word_boundary_window_frames", options.window);
        options.min_duration = settings_.value("word_boundary_min_duration_frames", options.min_duration);
        options.penalty      = settings_.value("word_boundary_penalty", options.penalty);
        math::refine_boundaries(positions, boundaries.as<float>(), ends, options); // without it, these are the times of the alignment
        const double seconds = static_cast<double>(hop_) / rate_;
        double       last    = 0;
        for (size_t w = 0, p = 0; w < words.size(); ++w) {
            const bool   timed = spelled[w].first != spelled[w].second;
            const double start = timed ? positions[p] * seconds : last, end = timed ? positions[p + 1] * seconds : last;
            if (timed) p += 2;
            for (size_t i = words[w].first; i < words[w].second; ++i) {
                tokens[i].start = start;
                tokens[i].end   = end;
            }
            last = end;
        }
    }

    std::shared_ptr<const Tokenizer> tokenizer_, aligner_;
    std::shared_ptr<Model>           graphs_;
    Decoder                          decoder_;
    nlohmann::json                   settings_;
    GenerationOptions                defaults_;
    int                              rate_ = 0, hop_ = 0;
    size_t                           window_ = 0, quiet_ = 0;
};

} // namespace

TFCPP_REGISTER(cohere_asr) {
    registry.add<SpeechSeq2SeqModel>({
        "cohere_asr",
        [](const ModelContext & c) { return c.has_type({ "cohere_asr", "cohere_asr_v2" }); },
        [](ModelContext & c) { return std::make_unique<CohereAsr>(c); },
    });
}

} // namespace transformers
