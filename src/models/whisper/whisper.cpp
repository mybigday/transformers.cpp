#include "core/register.h"
#include "models/common/hotwords.h"
#include "models/common/speech_language.h"
#include "math/attention_alignment.h"
#include "math/kernels.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace transformers {

namespace {

constexpr float  kNever         = -std::numeric_limits<float>::infinity();
constexpr double kTimestampStep = 0.02; // seconds from one timestamp token to the next, and for one output of the encoder

// The graphs of a Whisper model, which hears one window of audio at a time. The decoder gets what the encoder returns: its
// states, or for graphs with fixed shapes the keys and values of cross attention that it has made of them.
class Graphs {
public:
    explicit Graphs(ModelContext & context) : graphs_(load(context)), decoder_(graphs_, context.config()), encoder_(graphs_->session("encoder").bind()) {
        const Session & from = graphs_->session("encoder"), &to = graphs_->session("decoder");
        for (const auto & out : from.outputs()) {
            const std::string name = out.name == "last_hidden_state" ? "encoder_hidden_states" : out.name;
            const auto        in   = std::find_if(to.inputs().begin(), to.inputs().end(), [&](const ValueInfo & v) { return v.name == name; });
            if (in == to.inputs().end()) continue;
            if (in->quantization != out.quantization) throw Error("the encoder returns '" + out.name + "' with another scale than the decoder takes it");
            encoder_->output(out.name, Place::device);
            context_names_[name] = out.name;
        }
    }

    void encode(const Tensor & features) { // [1, mels, frames] of one window
        const auto & input = graphs_->session("encoder").input_info("input_features");
        cache_.clear();
        encoder_->input(input.name, make_value(input.dtype == DType::f32 ? features : from_float(input, features.shape(), features.as<float>())));
        encoder_->run();
        for (const auto & [in, out] : context_names_) context_[in] = encoder_->value(out);
    }

    // For the window that was encoded last
    Tensor    begin(const std::vector<int64_t> & prompt) { return decoder_.begin(cache_, { prompt }, prompt.size(), context_); }
    Generated generate(const std::vector<int64_t> & prompt, const GenerationOptions & options, const OnToken & on_token, const std::shared_ptr<const Tokenizer> & tokenizer) {
        return transformers::generate(decoder_, { prompt }, options, on_token, tokenizer, &cache_, context_).at(0);
    }

    using Head = std::pair<size_t, size_t>; // layer, and head in it

    // How much each of `ids` looks at each output of the encoder, by some heads: [heads, ids, outputs].
    bool   has_attention() const { return decoder_.has_output("cross_attentions.0"); }
    Tensor attention(const std::vector<int64_t> & ids, const std::vector<Head> & heads) {
        std::vector<std::string> names;
        for (const auto & [layer, head] : heads) {
            const std::string name = "cross_attentions." + std::to_string(layer);
            if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
        }
        const auto outputs = decoder_.outputs(ids, context_, names);
        Tensor     out;
        for (size_t h = 0; h < heads.size(); ++h) {
            const Tensor layer = to_float(*outputs.at("cross_attentions." + std::to_string(heads[h].first))); // [1, heads, ids, outputs]
            const Shape  shape = layer.shape();
            if (shape.size() != 4 || shape[2] != static_cast<int64_t>(ids.size()) || heads[h].second >= static_cast<size_t>(shape[1])) throw Error("the model returned cross attentions of an unknown shape");
            const auto size = static_cast<size_t>(shape[2] * shape[3]);
            if (h == 0) out = Tensor::uninitialized(DType::f32, { static_cast<int64_t>(heads.size()), shape[2], shape[3] });
            std::copy_n(layer.as<float>() + heads[h].second * size, size, out.as<float>() + h * size);
        }
        return out;
    }

private:
    static std::shared_ptr<Model> load(ModelContext & context) {
        SessionOptions session = context.options().session;
        if (session.last_position_of.empty()) session.last_position_of = "logits";
        return context.model({ { "encoder", "encoder_model" }, { "decoder", "decoder_model_merged" } }, session);
    }

    std::shared_ptr<Model>             graphs_;
    Decoder                            decoder_;
    AutoCache                          cache_;
    std::unique_ptr<Binding>           encoder_;
    std::map<std::string, std::string> context_names_; // the output of the encoder for an input of the decoder
    ValueMap                           context_;
};

// The rules for timestamps: text begins with one, they come in pairs, and there is one when that is more likely than
// any text.
class TimestampRules final : public LogitsProcessor {
public:
    TimestampRules(size_t prompt, int64_t eos, int64_t no_timestamps, std::optional<size_t> latest)
        : prompt_(prompt), eos_(static_cast<size_t>(eos)), first_(static_cast<size_t>(no_timestamps) + 1), latest_(latest) {}

    bool only_looks_at_ids() const override { return true; }
    void process(const std::vector<int64_t> & ids, float * logits, size_t count) override {
        if (first_ >= count || eos_ >= count) throw Error("the model has no timestamp tokens");
        const auto is_time = [&](size_t back) { return ids[ids.size() - back] >= static_cast<int64_t>(first_); };
        logits[first_ - 1] = kNever;
        const size_t made  = ids.size() - prompt_;
        if (made == 0) {
            std::fill_n(logits, first_, kNever);
            if (latest_ && first_ + *latest_ + 1 < count) std::fill(logits + first_ + *latest_ + 1, logits + count, kNever);
            return;
        }
        if (is_time(1)) {
            if (made < 2 || is_time(2)) {
                std::fill(logits + first_, logits + count, kNever);
            } else {
                std::fill_n(logits, eos_, kNever);
            }
        }
        // Whether all timestamps together are more likely than the most likely text. Both have the same sum of
        // probabilities to be divided by, so it is left out.
        const float * times = logits + first_;
        const size_t  n     = count - first_;
        const float   text = kernels_.max(logits, first_), high = kernels_.max(times, n);
        if (high == kNever) return;
        blocks_.assign((n + math::kBlock - 1) / math::kBlock, 0);
        kernels_.mass(times, n, high, blocks_.data());
        double mass = 0;
        for (const double b : blocks_) mass += b;
        if (static_cast<double>(high) + std::log(mass) > static_cast<double>(text)) std::fill_n(logits, first_, kNever);
    }

private:
    const math::Kernels & kernels_ = *math::available_kernels().front();
    size_t                prompt_, eos_, first_;
    std::optional<size_t> latest_;
    std::vector<double>   blocks_;
};

// The columns from `begin` on of [1, rows, columns], followed by zeros.
Tensor columns(const Tensor & from, size_t begin, size_t count) {
    const auto rows = static_cast<size_t>(from.shape()[1]), width = static_cast<size_t>(from.shape()[2]);
    if (begin == 0 && width == count) return from;
    Tensor       out  = Tensor(DType::f32, { 1, from.shape()[1], static_cast<int64_t>(count) });
    const size_t used = begin < width ? std::min(count, width - begin) : 0;
    for (size_t r = 0; r < rows; ++r) std::copy_n(from.as<float>() + r * width + begin, used, out.as<float>() + r * count);
    return out;
}

class Whisper final : public SpeechSeq2SeqModel {
public:
    explicit Whisper(ModelContext & context) : tokenizer_(context.tokenizer()), graphs_(context) {
        const auto config = context.json("generation_config.json");
        defaults_         = GenerationOptions::from_json(config);
        if (!defaults_.eos_token_id) defaults_.eos_token_id = GenerationOptions::from_json(context.config()).eos_token_id;
        if (!defaults_.eos_token_id || defaults_.eos_token_id->empty()) defaults_.eos_token_id = { token("<|endoftext|>") };

        // Old models have no generation config, or not all of this in it.
        const auto id = [&](const char * key, const char * name) {
            const auto found = find_integer(config, { key });
            return found ? *found : token(name);
        };
        start_         = id("decoder_start_token_id", "<|startoftranscript|>");
        no_timestamps_ = id("no_timestamps_token_id", "<|notimestamps|>");
        const auto ids = [&](const char * key) {
            std::map<std::string, int64_t> out;
            if (const auto * object = find_object(config, key)) object->get_to(out);
            return out;
        };
        languages_ = ids("lang_to_id");
        tasks_     = ids("task_to_id");
        if (config.value("is_multilingual", tokenizer_->token_to_id("<|startoftranscript|>").value_or(0) > 50257)) {
            if (languages_.empty()) {
                for (const auto & [text, value] : tokenizer_->vocab()) {
                    const bool may_be = text.size() < 8 && tag_name(text) && value > start_ && value < token("<|translate|>");
                    if (may_be) languages_[text] = value;
                }
            }
            if (tasks_.empty()) tasks_ = { { "transcribe", token("<|transcribe|>") }, { "translate", token("<|translate|>") } };
            multilingual_ = true;
        }
        if (const auto it = config.find("max_initial_timestamp_index"); it != config.end() && it->is_number_unsigned()) latest_ = it->get<size_t>();
        if (const auto it = config.find("alignment_heads"); it != config.end() && it->is_array()) it->get_to(heads_);
        median_width_ = context.config().value("median_filter_width", size_t(7));

        const auto & f = context.processor()->feature_extractor().config();
        hop_           = f.value("hop_length", size_t(160));
        window_        = f.value("n_samples", size_t(480000));
        frames_        = std::min(window_ / hop_, f.value("nb_max_frames", size_t(3000)));
        stride_        = std::max<size_t>(1, frames_ / context.config().value("max_source_positions", size_t(1500)));
    }

    size_t window() const override { return window_; }
    bool   has_timestamps() const override { return true; }

    std::unique_ptr<Stream> begin(const AutomaticSpeechRecognition::Options & options) override {
        const bool words = options.timestamps == AutomaticSpeechRecognition::Timestamps::word;
        if (words && heads_.empty()) throw Error("the model has no alignment_heads in generation_config.json, which timestamps of words need");
        if (words && !graphs_.has_attention()) throw Error("the model does not output its cross attentions, which timestamps of words need");
        if (!options.task.empty() && options.task != "transcribe" && options.task != "translate") throw Error("unknown task '" + options.task + "'");
        if (!multilingual_ && !(options.language.empty() && options.task.empty())) throw Error("the model knows only English, so it takes no language or task");
        return std::make_unique<Transcription>(*this, options);
    }

private:
    class Transcription final : public Stream {
    public:
        Transcription(Whisper & model, const AutomaticSpeechRecognition::Options & options) : model_(model), options_(options), generation_(options.with_defaults(model.defaults_)) {
            add_hotwords(generation_, options, model.tokenizer_);
        }

        // The tokens of `samples` of audio. With timestamps, each window begins where the last segment of the one before
        // ended. Tokens go to `on_tokens` when no later window can change them.
        std::vector<Token> generate(const ValueMap & features, size_t samples, const OnTokens & on_tokens) override {
            const Tensor mel = features.at("input_features")->to_cpu();
            if (prompt_.empty()) {
                times_ = options_.timestamps != AutomaticSpeechRecognition::Timestamps::none || samples > model_.window_;
                prepare(mel);
            }
            const bool         words    = options_.timestamps == AutomaticSpeechRecognition::Timestamps::word;
            const int64_t      text_end = model_.no_timestamps_; // greater ids are timestamps
            std::vector<Token> tokens;
            const size_t       total    = std::min((samples + model_.hop_ - 1) / model_.hop_, std::max(model_.frames_, static_cast<size_t>(mel.shape()[2])));
            for (size_t seek = 0; seek < total;) {
                const Tensor window = columns(mel, seek, model_.frames_);
                try {
                    if (window.data() != model_.encoded_.data()) model_.graphs_.encode(window);
                } catch (const Cancelled &) { // what the windows before had is still good
                    finish_ = FinishReason::cancelled;
                    break;
                }
                model_.encoded_ = window;

                const size_t         end = std::min(seek + model_.frames_, total);
                std::vector<int64_t> held; // text of a segment that is not closed yet
                int64_t              last = 0;
                const auto           give = [&] {
                    const bool more = on_tokens(held);
                    held.clear();
                    return more;
                };
                const auto result = model_.graphs_.generate(prompt_, generation_, [&](size_t, int64_t id) -> std::optional<FinishReason> {
                    const bool pair = times_ && id > text_end && last > text_end;
                    last            = id;
                    if (!times_ || id <= text_end) held.push_back(id);
                    if (times_ && !pair) return std::nullopt;
                    return give() ? std::nullopt : std::optional<FinishReason>(FinishReason::cancelled);
                }, model_.tokenizer_);
                if (result.finish != FinishReason::stop) finish_ = result.finish;
                const auto & ids  = result.ids;
                const auto   time = [&](size_t i) { return ids[i] > text_end; };

                // Text after the last pair of timestamps has no end, so the next window begins with it, unless there is
                // no more audio.
                size_t used = ids.size(), next = end;
                if (times_ && !(ids.size() > 1 && time(ids.size() - 1) && !time(ids.size() - 2))) {
                    for (size_t i = ids.size(); i-- > 1;) {
                        if (!time(i) || !time(i - 1)) continue;
                        const size_t moved = static_cast<size_t>(ids[i - 1] - text_end - 1) * model_.stride_;
                        if (moved > 0 && seek + moved < end) {
                            next = seek + moved;
                            used = i;
                        }
                        break;
                    }
                }
                if (used == ids.size() && finish_ != FinishReason::cancelled && !give()) finish_ = FinishReason::cancelled;

                std::vector<double> ends;
                try {
                    if (words) ends = align(ids, (end - seek) / model_.stride_);
                } catch (const Cancelled &) { // words without a time
                    finish_ = FinishReason::cancelled;
                    break;
                }
                const double              offset = static_cast<double>(seek / model_.stride_) * kTimestampStep;
                for (size_t i = 0; i < used; ++i) {
                    Token t;
                    t.id = ids[i];
                    if (times_ && time(i)) t.time = static_cast<double>(ids[i] - text_end - 1) * kTimestampStep + offset;
                    if (words) {
                        t.start = (i ? ends[i - 1] : 0) + offset;
                        t.end   = ends[i] + offset;
                    }
                    tokens.push_back(t);
                }
                if (finish_ == FinishReason::cancelled) break;
                seek = next;
            }
            return tokens;
        }

        std::string  language() const override { return language_; }
        FinishReason finish() const override { return finish_; }

    private:
        // Encodes the first window, and finds the tokens before the text, for which the language may have to be detected.
        void prepare(const Tensor & mel) {
            prompt_         = { model_.start_ };
            model_.encoded_ = columns(mel, 0, model_.frames_);
            model_.graphs_.encode(model_.encoded_);
            if (model_.multilingual_) {
                int64_t id = -1;
                if (!options_.language.empty()) {
                    language_      = speech_language(options_.language);
                    const auto it = model_.languages_.find("<|" + language_ + "|>");
                    if (it == model_.languages_.end()) throw Error("the model does not know the language '" + language_ + "'");
                    id = it->second;
                } else {
                    const Tensor logits = model_.graphs_.begin(prompt_);
                    float        best   = kNever;
                    for (const auto & [name, candidate] : model_.languages_) {
                        const float x = candidate >= 0 && candidate < logits.shape()[1] ? logits.as<float>()[candidate] : kNever;
                        if (x <= best) continue;
                        best      = x;
                        id        = candidate;
                        language_ = tag_name(name).value_or("");
                    }
                    if (id < 0) throw Error("the model has no languages");
                }
                const auto task = model_.tasks_.find(options_.task.empty() ? "transcribe" : options_.task);
                if (task == model_.tasks_.end()) throw Error("the model cannot " + options_.task);
                prompt_.push_back(id);
                prompt_.push_back(task->second);
            } else {
                language_ = "en";
            }
            if (times_) {
                generation_.logits_processors.push_back([&model = model_, prompt = prompt_.size()](const GenerationContext & c) {
                    return std::make_shared<TimestampRules>(prompt, c.eos_token_id.at(0), model.no_timestamps_, model.latest_);
                });
            } else {
                prompt_.push_back(model_.no_timestamps_);
            }
        }

        // When each token ends in the window that was encoded last, in seconds. While the model reads a token, it looks at
        // what the next one is for. So the times where that begins are those of the token after it, which is not what
        // transformers.js does, but OpenAI and transformers.
        std::vector<double> align(const std::vector<int64_t> & ids, size_t outputs) {
            if (ids.empty()) return {};
            std::vector<int64_t> all = prompt_;
            all.insert(all.end(), ids.begin(), ids.end());
            const Tensor       attention = model_.graphs_.attention(all, model_.heads_);
            const auto         width     = static_cast<size_t>(attention.shape()[2]);
            const size_t       frames    = std::clamp<size_t>(outputs, 1, width);
            std::vector<float> weights(model_.heads_.size() * ids.size() * frames);
            for (size_t h = 0; h < model_.heads_.size(); ++h) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    std::copy_n(attention.as<float>() + (h * all.size() + prompt_.size() + i) * width, frames, weights.data() + (h * ids.size() + i) * frames);
                }
            }
            std::vector<double> out;
            for (const size_t frame : math::align(weights.data(), model_.heads_.size(), ids.size(), frames, model_.median_width_)) out.push_back(static_cast<double>(frame) * kTimestampStep);
            return out;
        }

        Whisper &                           model_;
        AutomaticSpeechRecognition::Options options_;
        GenerationOptions                   generation_;
        std::vector<int64_t>                prompt_; // empty until the first part
        bool                                times_ = false;
        std::string                         language_;
        FinishReason                        finish_ = FinishReason::stop;
    };

    int64_t token(const char * name) const {
        const auto id = tokenizer_->token_to_id(name);
        if (!id) throw Error(std::string("the tokenizer has no token ") + name);
        return *id;
    }

    std::shared_ptr<const Tokenizer> tokenizer_;
    Graphs                           graphs_;
    GenerationOptions                defaults_;
    int64_t                          start_ = 0, no_timestamps_ = 0;
    bool                             multilingual_ = false;
    std::map<std::string, int64_t>   languages_, tasks_;
    std::optional<size_t>            latest_; // the first timestamp, in steps
    std::vector<Graphs::Head>        heads_;
    size_t                           median_width_;
    size_t                           hop_, window_, frames_; // the window in samples, and in frames of the features
    size_t                           stride_;                // frames for one output of the encoder
    Tensor                           encoded_;               // the features that the model has now
};

} // namespace

TFCPP_REGISTER(whisper_model) {
    registry.add<SpeechSeq2SeqModel>({
        "whisper",
        [](const ModelContext & c) {
            const std::string type = c.model_type();
            return type == "whisper" || type == "lite-whisper" || type == "whisper_static"; // the last one is a name for graphs with fixed shapes
        },
        [](ModelContext & c) { return std::make_unique<Whisper>(c); },
    });
}

} // namespace transformers
