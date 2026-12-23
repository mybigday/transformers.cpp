#include "core/register.h"
#include "models/common/single_graph.h"
#include "models/common/text_to_audio.h"
#include "utils/json.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <map>

namespace transformers {

namespace {

using unicode::Text;

const char * const kDigits[] = { "零", "一", "二", "三", "四", "五", "六", "七", "八", "九" };

bool is_digit(char32_t c) { return c >= '0' && c <= '9'; }
bool is_han(char32_t c) { return (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x20000 && c <= 0x323af) || c == 0x3007; }

std::string one_by_one(const Text & digits) {
    std::string out;
    for (const char32_t c : digits) out += kDigits[c - '0'];
    return out;
}

std::string in_words(Text digits) {
    static const char * const kSmall[] = { "", "十", "百", "千" };
    static const char * const kLarge[] = { "", "萬", "億", "兆", "京" };
    digits.erase(0, std::min(digits.find_first_not_of(U'0'), digits.size()));
    if (digits.empty()) return kDigits[0];
    if (digits.size() > 20) return one_by_one(digits);
    std::string out;
    bool        zero = false, group = false; // a zero is still to be read; the group of four digits is not empty
    for (size_t i = 0; i < digits.size(); ++i) {
        const size_t power = digits.size() - i - 1;
        if (digits[i] == '0') {
            zero = true;
        } else {
            if (zero && !out.empty()) out += kDigits[0];
            zero = false;
            group = true;
            // 10 to 19 have no "one" at the beginning
            if (!(digits.size() == 2 && i == 0 && digits[0] == '1')) out += kDigits[digits[i] - '0'];
            out += kSmall[power % 4];
        }
        if (power % 4 == 0) {
            if (group && power) out += kLarge[power / 4], zero = false;
            group = false;
        }
    }
    return out;
}

std::string normalize(const std::string & given) {
    static const std::map<char32_t, char32_t> kMarks{
        { U'，', ',' }, { U'、', ',' }, { U'；', ',' }, { U'：', ',' }, { U'。', '.' }, { U'？', '?' }, { U'！', '!' }, { U'（', ',' }, { U'）', ',' },
        { U'「', ',' }, { U'」', ',' }, { U'《', ',' }, { U'》', ',' }, { U'－', '-' }, { U'～', U'…' },
        { U'嗯', U'恩' }, { U'呣', U'母' }, // the model knows no syllables without a vowel
    };
    Text text;
    for (char32_t c : unicode::decode(given)) {
        if (c >= U'０' && c <= U'９') c = c - U'０' + '0';
        if (const auto it = kMarks.find(c); it != kMarks.end()) c = it->second;
        if (unicode::is_whitespace(c)) {
            if (!text.empty() && text.back() != ' ') text += U' ';
        } else if (c == '.' && text.size() >= 2 && text[text.size() - 1] == '.' && text[text.size() - 2] == '.') {
            text.resize(text.size() - 2);
            text += U'…';
        } else {
            text += c;
        }
    }
    while (!text.empty() && text.back() == ' ') text.pop_back();

    const auto digits_at = [&](size_t i) {
        size_t n = 0;
        while (i + n < text.size() && is_digit(text[i + n])) ++n;
        return n;
    };
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const bool starts = i == 0 || !(unicode::is_word(text[i - 1]) || text[i - 1] == '.');
        const bool sign   = (text[i] == '-' || text[i] == '+') && starts && digits_at(i + 1);
        if (!sign && !is_digit(text[i])) {
            unicode::append(out, text[i++]);
            continue;
        }
        if (sign) out += text[i++] == '-' ? "負" : "正";
        size_t n      = digits_at(i);
        Text   number = text.substr(i, n);
        i += n;
        if (n <= 3) { // thousands separators
            size_t to  = i;
            Text   all = number;
            while (to < text.size() && text[to] == ',' && digits_at(to + 1) == 3) {
                all += text.substr(to + 1, 3);
                to += 4;
            }
            number = std::move(all);
            i      = to;
        }
        out += in_words(std::move(number));
        if (i < text.size() && text[i] == '.' && (n = digits_at(i + 1))) {
            out += "點" + one_by_one(text.substr(i + 1, n));
            i += 1 + n;
        }
    }
    return out;
}

// A text encoder that also gets what a BERT says about the characters, all in one graph. It reads Chinese.
class BertVits2 final : public TextToAudioModel {
public:
    explicit BertVits2(ModelContext & context) : graph_(context), sampling_rate_(context.config().value("sampling_rate", 44100)) {
        auto processor = context.json("processor_config.json");
        if (!processor.contains("bert_tokenizers")) processor = context.json("preprocessor_config.json");
        const auto config    = context.json("tokenizer_config.json");
        const auto languages = config.value("languages", std::vector<std::string>{});
        for (const auto & [language, folder] : processor.value("bert_tokenizers", std::map<std::string, std::string>{})) {
            const auto it = std::find(languages.begin(), languages.end(), language);
            if (!starts_with(language, "zh") || it == languages.end()) continue;
            language_ = it - languages.begin();
            bert_     = load_tokenizer(context.source(), folder);
        }
        if (!bert_) throw Error("Bert-VITS2 is only implemented for Chinese, which this model does not have");
        auto table = context.json("zh_g2p.json");
        if (table.empty()) table = context.json("data/zh_g2p.json");
        phonemes_ = table.get<std::map<std::string, std::vector<std::string>>>();
        vocab_    = context.json("vocab.json").get<std::map<std::string, int64_t>>();
        blank_    = bool_or(config, "add_blank", true);
        pad_      = id_of(config.value("pad_token", "_"));
        unknown_  = id_of(config.value("unk_token", "UNK"));
        space_    = id_of(config.value("space_token", "SP"));
    }

    ValueMap encode(const Tokenizer &, const std::string & given, const TextToAudio::Options & options) const override {
        const std::string    text = normalize(given);
        std::vector<int64_t> ids, tones, counts; // of the phonemes; how many each character has
        const auto           add = [&](int64_t id, int64_t tone) {
            ids.push_back(id);
            tones.push_back(tone);
        };
        const Text characters = unicode::decode(text);
        for (size_t i = 0; i < characters.size();) {
            const char32_t c      = characters[i];
            const size_t   before = ids.size();
            if (is_han(c)) {
                std::string run;
                size_t      end = i;
                while (end < characters.size() && is_han(characters[end])) unicode::append(run, characters[end++]);
                if (!options.phonemize) throw Error("Bert-VITS2 needs the pinyin of the text: set phonemize");
                const auto syllables = split(options.phonemize(run));
                if (syllables.size() != end - i) throw Error("phonemize must return the pinyin of each character, separated by spaces: " + std::to_string(end - i) + " for '" + run + "', not " + std::to_string(syllables.size()));
                for (const auto & syllable : syllables) counts.push_back(add_syllable(syllable, add));
                i = end;
                continue;
            }
            std::string symbol;
            unicode::append(symbol, c);
            if (c == ' ') add(space_, 0);
            else if (unicode::is_word(c)) throw Error("Bert-VITS2 reads only Chinese, not '" + symbol + "'");
            else add(id_of(symbol), 0);
            if (c == ' ' && !counts.empty()) counts.back() += static_cast<int64_t>(ids.size() - before); // BERT has no token for it
            else counts.push_back(static_cast<int64_t>(ids.size() - before));
            ++i;
        }

        const auto bert = bert_->encode(text);
        if (counts.empty() || counts.size() + 2 != bert.ids.size()) throw Error("the text has symbols that the BERT of the model does not read one by one");
        std::vector<int64_t> languages(ids.size(), language_);
        if (blank_) {
            ids       = with_blanks(ids, pad_);
            tones     = with_blanks(tones, 0);
            languages = with_blanks(languages, 0);
            for (auto & n : counts) n *= 2;
            ++counts.front();
        }
        counts.insert(counts.begin(), 0); // [CLS]
        counts.push_back(0);              // [SEP]

        ValueMap   out;
        const auto put = [&](const char * name, const std::vector<int64_t> & values) { out[name] = make_value(to_integers(DType::i64, { 1, static_cast<int64_t>(values.size()) }, values)); };
        put("input_ids", ids);
        put("attention_mask", std::vector<int64_t>(ids.size(), 1));
        put("tone_ids", tones);
        put("language_ids", languages);
        put("word_to_phoneme", counts);
        put("bert_input_ids", bert.ids);
        put("bert_attention_mask", bert.attention_mask);
        return out;
    }

    Audio generate(const ValueMap & inputs, const TextToAudio::Options &) override { return to_audio(*graph_.run(inputs).at("waveform"), sampling_rate_); }

private:
    int64_t id_of(const std::string & phoneme) const {
        const auto it = vocab_.find(phoneme);
        return it != vocab_.end() ? it->second : unknown_;
    }

    template <class Add> int64_t add_syllable(std::string pinyin, Add && add) const {
        int64_t tone = 5; // the neutral one
        if (is_digit(static_cast<unsigned char>(pinyin.back()))) {
            tone = pinyin.back() - '0';
            pinyin.pop_back();
        }
        pinyin        = replace_text(replace_text(lowercase_ascii(pinyin), "ü", "v"), "u:", "v");
        const auto it = phonemes_.find(pinyin);
        if (it == phonemes_.end()) throw Error("the model does not know the pinyin '" + pinyin + "'");
        for (const auto & phoneme : it->second) add(id_of(phoneme), tone);
        return static_cast<int64_t>(it->second.size());
    }

    static std::vector<std::string> split(const std::string & text) {
        std::vector<std::string> out;
        for (size_t at = 0; (at = text.find_first_not_of(" \n\t", at)) != std::string::npos;) {
            const size_t end = std::min(text.find_first_of(" \n\t", at), text.size());
            out.push_back(text.substr(at, end - at));
            at = end;
        }
        return out;
    }

    static std::vector<int64_t> with_blanks(const std::vector<int64_t> & x, int64_t blank) {
        std::vector<int64_t> out(x.size() * 2 + 1, blank);
        for (size_t i = 0; i < x.size(); ++i) out[2 * i + 1] = x[i];
        return out;
    }

    SingleGraph                                        graph_;
    int                                             sampling_rate_;
    std::shared_ptr<const Tokenizer>                bert_;
    std::map<std::string, std::vector<std::string>> phonemes_; // of a syllable
    std::map<std::string, int64_t>                  vocab_;
    int64_t                                         language_ = 0, pad_ = 0, unknown_ = 0, space_ = 0;
    bool                                            blank_;
};

} // namespace

TFCPP_REGISTER(bert_vits2) {
    registry.add<TextToAudioModel>({
        "bert_vits2",
        [](const ModelContext & c) { return c.has_type({ "bert_vits2" }) && c.has_graph("model"); },
        [](ModelContext & c) { return std::make_unique<BertVits2>(c); },
    });
}

} // namespace transformers
