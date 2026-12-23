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

// The two phonemes of a syllable. Some repos have them as a table, zh_g2p.json, which says the same.
std::pair<std::string, std::string> phonemes_of_syllable(const std::string & pinyin) {
    if (pinyin.empty()) return {};
    const char first = pinyin[0];
    if (first == 'a' || first == 'e' || first == 'o') return { std::string(2, static_cast<char>(first - 'a' + 'A')), pinyin };
    if (pinyin == "yan") return { "y", "En" };
    if (pinyin == "ye") return { "y", "E" };
    const size_t      length  = starts_with(pinyin, "zh") || starts_with(pinyin, "ch") || starts_with(pinyin, "sh") ? 2 : 1;
    const std::string initial = pinyin.substr(0, length);
    std::string       final     = pinyin.substr(length);
    const auto        is_one_of = [&](const char * letters) { return length == 1 && std::string(letters).find(first) != std::string::npos; };
    if (final == "i" && (length == 2 || first == 'r')) final = "ir";
    else if (final == "i" && is_one_of("zcs")) final = "i0";
    else if (starts_with(final, "u") && is_one_of("jqxy")) final[0] = 'v'; // it is written as "u", and said as "ü"
    return { initial, final };
}

// A letter of a word in another script. Those of numbers are Chinese by now.
bool is_letter(char32_t c) { return unicode::is_word(c) && !unicode::is_han(c); }

// Marks and joiners of emoji are of \w too, but begin no word.
bool begins_word(char32_t c) { return is_letter(c) && !unicode::is_mark(c) && c != 0x200c && c != 0x200d; }

// English sounds: IPA, also with the letters that Phonemis has for two sounds, and the ARPAbet names of the vocabulary.
// The longest come first.
const std::pair<const char32_t *, const char *> kSounds[] = {
    { U"tʃ", "ch" }, { U"dʒ", "jh" }, { U"eɪ", "ey" }, { U"aɪ", "ay" }, { U"aʊ", "aw" }, { U"ɔɪ", "oy" }, { U"oʊ", "ow" }, { U"əʊ", "ow" }, { U"ɜɹ", "er" }, { U"əɹ", "er" },
    { U"ʧ", "ch" }, { U"ʤ", "jh" }, { U"A", "ey" }, { U"I", "ay" }, { U"W", "aw" }, { U"Y", "oy" }, { U"O", "ow" }, { U"Q", "ow" }, { U"ɝ", "er" }, { U"ɚ", "er" }, { U"ɜ", "er" },
    { U"ɑ", "aa" }, { U"a", "aa" }, { U"ɒ", "aa" }, { U"æ", "ae" }, { U"ə", "ah" }, { U"ᵊ", "ah" }, { U"ʌ", "ah" }, { U"ɐ", "ah" }, { U"ɔ", "ao" }, { U"o", "ow" }, { U"ɛ", "eh" }, { U"e", "eh" },
    { U"ɪ", "ih" }, { U"ᵻ", "ih" }, { U"i", "iy" }, { U"ʊ", "uh" }, { U"u", "uw" },
    { U"b", "b" }, { U"d", "d" }, { U"ð", "dh" }, { U"f", "f" }, { U"g", "g" }, { U"ɡ", "g" }, { U"h", "hh" }, { U"j", "y" }, { U"k", "k" }, { U"l", "l" }, { U"ɫ", "l" }, { U"m", "m" }, { U"n", "n" },
    { U"ŋ", "ng" }, { U"p", "p" }, { U"r", "r" }, { U"ɹ", "r" }, { U"s", "s" }, { U"ʃ", "sh" }, { U"t", "t" }, { U"ɾ", "t" }, { U"T", "t" }, { U"θ", "th" }, { U"v", "V" }, // "v" is a Chinese vowel
    { U"w", "w" }, { U"z", "z" }, { U"ʒ", "zh" },
};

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
        { U'’', '\'' }, { U'嗯', U'恩' }, { U'呣', U'母' }, // the model knows no syllables without a vowel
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

// A text encoder that also gets what a BERT says about the characters, all in one graph. It reads Chinese, and
// words of other scripts between it with the sounds of English.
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
        // Some repos do not say that their BERT is uncased. Then each word with a capital would be unknown to it.
        uncased_  = !bert_->token_to_id("A");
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
            if (unicode::is_han(c)) {
                std::string run;
                size_t      end = i;
                while (end < characters.size() && unicode::is_han(characters[end])) unicode::append(run, characters[end++]);
                if (!options.phonemize) throw Error("Bert-VITS2 needs the pinyin of the text: set phonemize");
                const auto syllables = split(options.phonemize(run));
                if (syllables.size() != end - i) throw Error("phonemize must return the pinyin of each character, separated by spaces: " + std::to_string(end - i) + " for '" + run + "', not " + std::to_string(syllables.size()));
                for (const auto & syllable : syllables) counts.push_back(add_syllable(syllable, add));
                i = end;
                continue;
            }
            if (begins_word(c) || (c != ' ' && !unicode::is_bert_punctuation(c))) {
                i = add_words(characters, i, options, add, counts);
                continue;
            }
            std::string symbol;
            unicode::append(symbol, c);
            if (c == ' ') add(space_, 0);
            else add(id_of(symbol), 0);
            if (c == ' ' && !counts.empty()) counts.back() += static_cast<int64_t>(ids.size() - before); // BERT has no token for it
            else counts.push_back(static_cast<int64_t>(ids.size() - before));
            ++i;
        }

        const auto bert = encode_for_bert(text);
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
    Encoding encode_for_bert(const std::string & text) const { return bert_->encode(uncased_ ? lowercase_ascii(text) : text); }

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
        const auto [initial, final] = phonemes_of_syllable(pinyin);
        if (!vocab_.count(initial) || !vocab_.count(final)) throw Error("the model does not know the pinyin '" + pinyin + "'");
        add(vocab_.at(initial), tone);
        add(vocab_.at(final), tone);
        return 2;
    }

    // Adds what BERT takes as one piece: a word, also with an apostrophe or with symbols that are not punctuation, as in "m²".
    // It makes one or more tokens of it, which share the phonemes. Returns where it ends.
    template <class Add> size_t add_words(const Text & text, size_t i, const TextToAudio::Options & options, Add && add, std::vector<int64_t> & counts) const {
        const auto  letter_at = [&](size_t at) { return at < text.size() && is_letter(text[at]); };
        std::string piece;
        size_t      count = 0;
        const auto  add_one = [&](int64_t id) {
            add(id, 0);
            ++count;
        };
        while (i < text.size() && text[i] != ' ' && !unicode::is_han(text[i]) && (begins_word(text[i]) || !unicode::is_bert_punctuation(text[i]))) {
            if (!begins_word(text[i])) {
                unicode::append(piece, text[i]);
                if (!is_letter(text[i]) && !unicode::is_control(text[i])) add_one(unknown_); // BERT drops those
                ++i;
                continue;
            }
            std::string word;
            for (; letter_at(i) || (i < text.size() && text[i] == '\'' && letter_at(i + 1)); ++i) unicode::append(word, text[i]);
            piece += word;
            for (const int64_t id : phonemes_of(word, options)) add_one(id);
        }
        const size_t tokens = encode_for_bert(piece).ids.size() - 2; // without [CLS] and [SEP]
        for (size_t k = 0; k < tokens; ++k) counts.push_back(static_cast<int64_t>(count * (k + 1) / tokens - count * k / tokens));
        return i;
    }

    std::vector<int64_t> phonemes_of(const std::string & word, const TextToAudio::Options & options) const {
        const std::string said = options.phonemize ? options.phonemize(word) : word;
        // pinyin() gives back what is not Chinese. A single letter can be its own sound.
        if (said == word && word.size() > 1) throw Error("Bert-VITS2 needs the phonemes of '" + word + "', in IPA: set phonemize, for example to chinese_and_words()");
        const Text           ipa = unicode::decode(said);
        std::vector<int64_t> out;
        for (size_t i = 0; i < ipa.size();) {
            const auto sound = std::find_if(std::begin(kSounds), std::end(kSounds), [&](const auto & s) { return ipa.compare(i, Text(s.first).size(), s.first) == 0; });
            if (sound != std::end(kSounds)) {
                out.push_back(id_of(sound->second));
                i += Text(sound->first).size();
                continue;
            }
            // Marks of stress and length are letters to Unicode ("Lm"), and say nothing here.
            const char32_t c = ipa[i++];
            if (begins_word(c) && !(c >= 0x2b0 && c <= 0x2ff)) out.push_back(unknown_);
        }
        return out;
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

    SingleGraph                      graph_;
    int                              sampling_rate_;
    std::shared_ptr<const Tokenizer> bert_;
    std::map<std::string, int64_t>   vocab_;
    int64_t                          language_ = 0, pad_ = 0, unknown_ = 0, space_ = 0;
    bool                             blank_, uncased_;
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
