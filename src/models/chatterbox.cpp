#include "core/register.h"
#include "models/common/text_to_audio.h"
#include "transformers/voices.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace transformers {

namespace {

constexpr int64_t kStartSpeech = 6561, kStopSpeech = 6562, kSilence = 4299;

// A language model that goes on with the speech tokens of a recording, and a decoder that makes a waveform of them in the
// voice of the recording. Chatterbox, Chatterbox Turbo and Chatterbox Multilingual.
class Chatterbox final : public TextToAudioModel {
public:
    explicit Chatterbox(ModelContext & context)
        : graphs_(context.model({ { "speech_encoder", "speech_encoder" }, { "embed", "embed_tokens" }, { "decoder", "language_model" }, { "speech_decoder", "conditional_decoder" } }, session_of(context))),
          decoder_(graphs_, context.config(), "decoder", [this](const auto & ids, size_t rows, size_t first, const ValueMap & values) { return embed(ids, rows, first, values); }) {
        defaults_.do_sample          = true;
        defaults_.temperature        = 0.8;
        defaults_.repetition_penalty = 1.2;
        defaults_.eos_token_id       = { kStopSpeech };
        if (const auto file = context.source().find("Cangjie5_TC.json")) read_cangjie(nlohmann::json::parse(file->text()));
    }

    Prompt prompt(const std::string & given, const TextToAudio::Options & options) const override {
        std::string text = TextToAudioModel::prompt(given, options).text;
        if (cangjie_.empty()) return { text };
        // "[zh] ...": the multilingual model reads Chinese as the keys of Cangjie. It wants Japanese in kana.
        const bool tagged = text.size() > 3 && text[0] == '[' && text.find(']') <= 4;
        if (!tagged || lowercase_ascii(text.substr(1, text.find(']') - 1)) == "zh") text = to_cangjie(text);
        for (const auto & [from, to] : kPlain) text = replace_text(std::move(text), from, to);
        return { text };
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & given) override {
        const Tensor ids  = tokens.at("input_ids")->to_cpu();
        auto options      = given.with_defaults(defaults_);
        if (!options.max_new_tokens && !options.max_length) options.max_new_tokens = std::clamp<size_t>(ids.count() * 24, 256, 1536); // so that it does not babble on

        const ValueMap   voice = voice_of(given);
        const Tensor     heard = to_float(*voice.at("audio_features"));
        ValueMap         context;
        std::vector<int64_t> positions(ids.count());
        int64_t              place = 0;
        for (size_t i = 0; i < positions.size(); ++i) positions[i] = ids.as<int64_t>()[i] >= kStartSpeech ? 0 : place++;
        context["exaggeration"] = make_value(Tensor::from(DType::f32, { 1 }, std::vector<float>{ static_cast<float>(given.exaggeration) }));
        const Tensor text       = to_float(*run_embed(ids, positions, context));

        const Shape shape{ 1, heard.shape()[1] + text.shape()[1], text.shape()[2] };
        Tensor      all = Tensor::uninitialized(DType::f32, shape);
        std::copy_n(heard.as<float>(), heard.count(), all.as<float>());
        std::copy_n(text.as<float>(), text.count(), all.as<float>() + heard.count());
        context["inputs_embeds"] = make_value(std::move(all));

        // Ids that no token has stand for the recording and the text. Tokens of text have the numbers of some that are speech, which
        // the penalty for repetition would take for these.
        std::vector<int64_t> prompt(static_cast<size_t>(shape[1]), -1);
        prompt.back() = kStartSpeech;
        const auto chosen = transformers::generate(decoder_, { prompt }, options, nullptr, nullptr, nullptr, context).at(0).ids;

        const Tensor         begin = voice.at("audio_tokens")->to_cpu();
        std::vector<int64_t> speech(begin.as<int64_t>(), begin.as<int64_t>() + begin.count());
        speech.insert(speech.end(), chosen.begin(), chosen.end());
        speech.insert(speech.end(), 3, kSilence);
        ValueMap values         = voice;
        values["speech_tokens"] = make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(speech.size()) }, speech));
        return to_audio(*graphs_->run("speech_decoder", values).at("waveform"), kRate);
    }

    int      speaker_sampling_rate() const override { return kRate; }
    ValueMap encode_speaker(const Audio & audio) override {
        return graphs_->run("speech_encoder", { { "audio_values", make_value(Tensor::from(DType::f32, { 1, static_cast<int64_t>(audio.samples.size()) }, audio.samples)) } });
    }

private:
    static constexpr int kRate = 24000;

    // What is not in the vocabulary, or has no embedding
    static constexpr std::array<std::pair<const char *, const char *>, 43> kPlain{ {
        { "！", "!" }, { "。", "." }, { "？", "?" }, { "、", "," }, { "，", "," }, { "：", ":" }, { "；", ";" }, { "「", "\"" }, { "」", "\"" }, { "『", "'" }, { "』", "'" }, { "（", "(" },
        { "）", ")" }, { "【", "[" }, { "】", "]" }, { "—", "-" }, { "…", "..." }, { "～", "~" }, { "が", "ga" }, { "ぎ", "gi" }, { "ぐ", "gu" }, { "げ", "ge" }, { "ご", "go" }, { "ざ", "za" },
        { "じ", "ji" }, { "ず", "zu" }, { "ぜ", "ze" }, { "ぞ", "zo" }, { "だ", "da" }, { "ぢ", "ji" }, { "づ", "zu" }, { "で", "de" }, { "ど", "do" }, { "ば", "ba" }, { "び", "bi" }, { "ぶ", "bu" },
        { "べ", "be" }, { "ぼ", "bo" }, { "ぱ", "pa" }, { "ぴ", "pi" }, { "ぷ", "pu" }, { "ぺ", "pe" }, { "ぽ", "po" },
    } };

    static SessionOptions session_of(ModelContext & context) {
        SessionOptions session = context.options().session;
        if (session.last_position_of.empty()) session.last_position_of = "logits";
        return session;
    }

    ValuePtr run_embed(const Tensor & ids, const std::vector<int64_t> & positions, const ValueMap & context) const {
        ValueMap values        = context;
        values["input_ids"]    = make_value(ids);
        values["position_ids"] = make_value(to_integers(DType::i64, ids.shape(), positions));
        return graphs_->run("embed", values).at("inputs_embeds");
    }

    // Of speech tokens, which the model counts from the beginning of the speech
    ValuePtr embed(const std::vector<int64_t> & ids, size_t rows, size_t first, const ValueMap & context) const {
        const Shape shape{ static_cast<int64_t>(rows), static_cast<int64_t>(ids.size() / rows) };
        const auto  prompt = context.at("inputs_embeds")->shape()[1];
        return run_embed(to_integers(DType::i64, shape, ids), std::vector<int64_t>(ids.size(), static_cast<int64_t>(first) - prompt + 1), context);
    }

    // What the model makes of the recording, which takes a while; kept for the next call with the same one
    ValueMap voice_of(const TextToAudio::Options & options) {
        if (options.prepared_speaker) {
            ValueMap out;
            for (const auto & [name, value] : options.prepared_speaker->values()) out[name] = make_value(value);
            for (const char * name : { "audio_features", "audio_tokens" }) {
                if (!out.count(name)) throw Error(std::string("the speaker has no '") + name + "'");
            }
            return out;
        }
        if (!options.speaker_audio || options.speaker_audio->samples.empty()) throw Error("the model needs a voice: set speaker_audio or prepared_speaker");
        const Audio & audio = *options.speaker_audio;
        if (audio.sampling_rate != kRate) throw Error("speaker_audio must have " + std::to_string(kRate) + " samples per second, not " + std::to_string(audio.sampling_rate));
        if (voice_.empty() || heard_ != audio.samples) {
            voice_ = encode_speaker(audio);
            heard_ = audio.samples;
        }
        return voice_;
    }

    // Of "<character>\t<keys>". Characters with the same keys have a number, but for the first one. Many characters are there more than
    // once, and the last keys count.
    void read_cangjie(const nlohmann::json & list) {
        std::map<std::string, std::vector<std::string>> same;
        for (const auto & entry : list) {
            const auto   text = entry.get<std::string>();
            const size_t tab  = text.find('\t');
            if (tab == std::string::npos || tab == 0) continue;
            std::string code = text.substr(tab + 1, text.find('\t', tab + 1) - tab - 1);
            const std::string character = text.substr(0, tab);
            auto &            all       = same[code];
            const size_t      number    = static_cast<size_t>(std::find(all.begin(), all.end(), character) - all.begin());
            all.push_back(character);
            if (number) code += std::to_string(number);
            std::string keys;
            for (const char key : code) (keys += "[cj_") += { key, ']' };
            cangjie_[character] = keys + "[cj_.]";
        }
    }

    std::string to_cangjie(const std::string & text) const {
        std::string out;
        unicode::for_each(text, [&](char32_t c, size_t start, size_t end) {
            const std::string character = text.substr(start, end - start);
            const auto        it        = cangjie_.find(character);
            if (!unicode::is_han(c) || c == 0x3007) out += character; // the list has punctuation too, which the model would say
            else if (it != cangjie_.end()) out += it->second;
        });
        return out;
    }

    std::shared_ptr<Model>             graphs_;
    Decoder                            decoder_;
    GenerationOptions                  defaults_;
    std::map<std::string, std::string> cangjie_;
    std::vector<float>                 heard_;
    ValueMap                           voice_;
};

} // namespace

TFCPP_REGISTER(chatterbox) {
    registry.add<TextToAudioModel>({
        "chatterbox",
        [](const ModelContext & c) { return c.has_type({ "chatterbox" }) && c.has_graph("conditional_decoder"); },
        [](ModelContext & c) { return std::make_unique<Chatterbox>(c); },
    });
}

} // namespace transformers
