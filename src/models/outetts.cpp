#include "core/register.h"
#include "models/common/text_to_audio.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <cmath>
#include <unordered_map>

// OuteTTS: a language model that writes words together with their sound, as the codes of an audio codec. The codec is
// another model, LoadOptions::parts["codec"], or the graph "codec_decode" of this one. The names of the versions are those
// of the prompts in the outetts library.
//   v1: OuteTTS 0.2, English            codec: WavTokenizer
//   v2: OuteTTS 0.3, in Latin letters   codec: WavTokenizer
//   v3: OuteTTS 1.0, any language       codec: DAC, with two codebooks
namespace transformers {

namespace {

constexpr int kRate = 24000;

const char * const kSmall[] = { "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen" };
const char * const kTens[]  = { "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" };

std::string in_words(uint64_t n) {
    if (n < 20) return kSmall[n];
    if (n < 100) return kTens[n / 10] + (n % 10 ? std::string("-") + kSmall[n % 10] : "");
    static constexpr std::pair<uint64_t, const char *> kUnits[] = { { 1000000000000000, " quadrillion" }, { 1000000000000, " trillion" }, { 1000000000, " billion" }, { 1000000, " million" }, { 1000, " thousand" }, { 100, " hundred" } };
    for (const auto & [size, name] : kUnits) {
        if (n < size) continue;
        const uint64_t rest = n % size;
        return in_words(n / size) + name + (!rest ? "" : (rest < 100 ? " and " : ", ") + in_words(rest));
    }
    return {};
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// Numbers as English words. "1,000" is one number; numbers that are too long are read digit by digit.
std::string spell_numbers(const std::string & text) {
    std::string  out;
    const size_t n         = text.size();
    const auto   digits_at = [&](size_t i) {
        size_t count = 0;
        while (i + count < n && is_digit(text[i + count])) ++count;
        return count;
    };
    const auto one_by_one = [](const std::string & digits) {
        std::string words;
        for (const char c : digits) (words += words.empty() ? "" : " ") += kSmall[c - '0'];
        return words;
    };
    for (size_t i = 0; i < n;) {
        size_t count = digits_at(i);
        if (!count) {
            out += text[i++];
            continue;
        }
        std::string number = text.substr(i, count);
        size_t      end    = i + count;
        if (count <= 3 && (i == 0 || (text[i - 1] != ',' && text[i - 1] != '.'))) { // are there thousands separators?
            std::string all = number;
            size_t      to  = end;
            while (to < n && text[to] == ',' && digits_at(to + 1) == 3) {
                all += text.substr(to + 1, 3);
                to += 4;
            }
            if (!(to < n && text[to] == ',' && digits_at(to + 1))) { // else it is a list
                number = std::move(all);
                end    = to;
            }
        }
        out += number.size() <= 15 ? in_words(std::stoull(number)) : one_by_one(number);
        if (end < n && text[end] == '.') {
            if (const size_t places = digits_at(end + 1)) {
                std::string fraction = text.substr(end + 1, places);
                fraction.resize(fraction.find_last_not_of('0') + 1);
                if (!fraction.empty()) out += " point " + one_by_one(fraction);
                end += 1 + places;
            }
        }
        i = end;
    }
    return out;
}

std::string tag(const char * name, int64_t value) { return "<|" + std::string(name) + std::to_string(value) + "|>"; }

std::string time_tag(double seconds) {
    const auto        hundredths = std::llround(seconds * 100);
    const std::string rest       = std::to_string(hundredths % 100);
    return "<|t_" + std::to_string(hundredths / 100) + "." + (rest.size() < 2 ? "0" : "") + rest + "|>";
}

std::string codes_of(const nlohmann::json & word) {
    std::string out;
    for (const auto & code : word.at("codes")) out += tag("", code.get<int64_t>());
    return out;
}

template <class Words, class F> std::string join(const Words & words, const std::string & separator, F && text) {
    std::string out;
    bool        first = true;
    for (const auto & word : words) {
        if (!first) out += separator;
        first = false;
        out += text(word);
    }
    return out;
}

std::string prompt_v1(const std::string & text, const nlohmann::json & speaker) {
    const auto words_of = [](const std::string & from) {
        std::vector<std::string> words(1);
        for (const char c : lowercase_ascii(spell_numbers(from))) {
            if (c >= 'a' && c <= 'z') words.back() += c;
            else if (std::string_view(" \t\n\r,./\\_-").find(c) != std::string_view::npos && !words.back().empty()) words.emplace_back();
        }
        if (words.back().empty()) words.pop_back();
        return words;
    };
    const auto wanted = words_of(text);
    if (wanted.empty()) throw Error("the model reads only English, and the text has no such letters");
    auto        words = speaker.is_null() ? wanted : words_of(speaker.at("text").get<std::string>());
    std::string audio;
    if (!speaker.is_null()) {
        words.insert(words.end(), wanted.begin(), wanted.end());
        audio = join(speaker.at("words"), "\n", [](const nlohmann::json & w) {
            return w.at("word").get<std::string>() + time_tag(w.at("duration").get<double>()) + "<|code_start|>" + codes_of(w) + "<|code_end|>";
        });
    }
    return "<|text_start|>" + join(words, "<|text_sep|>", [](const std::string & w) { return w; }) + "<|text_end|>\n<|audio_start|>\n" + audio;
}

struct Word {
    std::string text;
    std::string after; // tokens of punctuation
};

std::vector<Word> words_v2(const std::string & given) {
    static const std::map<char32_t, const char *> kPunctuation{
        { U'.', "<|period|>" }, { U'!', "<|exclamation_mark|>" }, { U'?', "<|question_mark|>" }, { U',', "<|comma|>" }, { U'"', "<|double_quote|>" },
        { U'\u201e', "<|double_quote|>" }, { U'\u201c', "<|double_quote|>" }, { U'\u201d', "<|double_quote|>" }, { U'\u00a1', "<|exclamation_mark|>" }, { U'\u00bf', "<|question_mark|>" },
        { U'\u2026', "<|period|><|period|><|period|>" }, { U'\u3002', "<|period|>" }, { U'\uff01', "<|exclamation_mark|>" }, { U'\uff1f', "<|question_mark|>" }, { U'\uff0c', "<|comma|>" }, { U'\u061f', "<|question_mark|>" },
    };
    static const std::map<char32_t, const char *> kLatin{ { U'\u00df', "ss" }, { U'\u00e6', "ae" }, { U'\u0153', "oe" }, { U'\u00f8', "o" }, { U'\u0142', "l" }, { U'\u0111', "d" }, { U'\u00f0', "d" }, { U'\u00fe', "th" }, { U'\u0131', "i" } };

    std::vector<Word> words;
    std::string       word;
    unicode::Text     marks; // between two words
    const auto        end_marks = [&] {
        // Several in a row, such as `."`, have no token.
        if (marks.size() == 1 && !words.empty()) {
            if (const auto it = kPunctuation.find(marks[0]); it != kPunctuation.end()) words.back().after += it->second;
        }
        marks.clear();
    };
    const auto end_word = [&] {
        if (!word.empty()) words.push_back({ std::move(word), {} });
        word.clear();
    };
    unicode::for_each(spell_numbers(given), [&](char32_t c, size_t, size_t) {
        c = unicode::lowercase(c);
        if (c == '\'' || c == '`' || c == U'\u2019') return;
        if (unicode::is_word(c)) {
            end_marks();
            if (const auto it = kLatin.find(c); it != kLatin.end()) {
                word += it->second;
                return;
            }
            unicode::Text parts;
            unicode::decompose(c, true, parts);
            for (const char32_t part : parts) {
                if (part >= 'a' && part <= 'z') word += static_cast<char>(part);
                else if (part >= 0x80 && !unicode::is_mark(part)) throw Error("the model reads only Latin letters: set `phonemize` to a function that writes the text with those");
            }
        } else {
            end_word();
            if (unicode::is_whitespace(c)) end_marks();
            else marks += c;
        }
    });
    end_word();
    end_marks();
    return words;
}

std::string prompt_v2(const std::string & text, const nlohmann::json & speaker) {
    // Emotions, "<|emotion_start|>...<|emotion_end|>", stay as they are.
    const std::string begin = "<|emotion_start|>", end = "<|emotion_end|>";
    const auto        words_of = [&](const std::string & from) {
        std::vector<Word> words;
        for (size_t at = 0; at < from.size();) {
            const size_t open  = from.find(begin, at);
            const size_t close = open == std::string::npos ? open : from.find(end, open);
            const size_t stop  = close == std::string::npos ? from.size() : open;
            for (auto & word : words_v2(from.substr(at, stop - at))) words.push_back(std::move(word));
            if (close != std::string::npos) words.push_back({ from.substr(open, close + end.size() - open), {} });
            at = close == std::string::npos ? from.size() : close + end.size();
        }
        return words;
    };
    const auto  plain = [](const Word & w) { return w.text + w.after; };
    std::string words = join(words_of(text), "<|space|>", plain), audio;
    if (words.empty()) throw Error("the text has no words");
    if (!speaker.is_null()) {
        const auto   said  = words_of(speaker.at("text").get<std::string>());
        const auto & codes = speaker.at("words");
        size_t       next  = 0;
        words              = join(said, "<|space|>", plain) + "<|space|>" + words;
        audio              = join(said, "<|space|>\n", [&](const Word & w) {
            if (starts_with(w.text, begin)) return w.text;
            if (next >= codes.size() || codes[next].at("word") != w.text) throw Error("the words of the speaker are not those of its text, from '" + w.text + "' on");
            const auto & sound = codes[next++];
            return w.text + w.after + time_tag(sound.at("duration").get<double>()) + codes_of(sound);
        });
        audio += "<|space|>\n";
    }
    return "<|text_start|>" + words + "<|text_end|>\n<|audio_start|>\n" + audio;
}

std::string normalize_v3(std::string text) {
    static const std::string                                      w = unicode::kWord;
    static const std::vector<std::pair<unicode::Regex, std::string>> rules = [] {
        const std::pair<std::string, std::string> list[] = {
            { R"(\x{2026}|\.{2,})", "..." },
            { R"([\x{ab}\x{bb}\x{201c}\x{201d}\x{201e}\x{201f}])", "\"" },
            { R"([`\x{b4}\x{2018}\x{2019}\x{201b}\x{2039}\x{203a}])", "'" },
            { R"([\x{2010}\x{2013}\x{2014}\x{2015}\x{2212}])", "-" },
            { R"(-{2,})", "-" },
            { R"([\x{00}-\x{1f}\x{7f}-\x{9f}\x{ad}\x{200b}-\x{200d}\x{feff}])", "" },
            { R"(\s+)", " " },
            { R"(\s+(?=[!,.:;?]))", "" },
            { R"((?<=[!,.:;?])(?=[^\s!,.:;?]))", " " },
            { "(?<=" + w + R"()\s+'\s*(?=)" + w + ")", "'" },
            { "(?<=" + w + R"()\s+'(?=[\s!,.:;?]|$))", "'" },
            { "(?<=" + w + R"()\s*'\s*(?=[DEMNRSTdemnrst](?!)" + w + "))", "'" },
            { R"((?<=([!?]))\1+)", "" },
            { R"(\s+)", " " },
            { "\"", "" },
        };
        std::vector<std::pair<unicode::Regex, std::string>> out;
        for (const auto & [pattern, to] : list) out.emplace_back(unicode::Regex(pattern), to);
        return out;
    }();
    text = unicode::sanitize(text);
    std::vector<unicode::Regex::Match> found;
    for (const auto & [regex, to] : rules) {
        unicode::Regex::Matcher(regex).find_all(text, found, true);
        std::string out;
        size_t      at = 0;
        for (const auto & m : found) {
            out.append(text, at, m.start - at) += to;
            at = m.end;
        }
        text = out.append(text, at, std::string::npos);
    }
    return trim(text);
}

std::string prompt_v3(const std::string & given, const nlohmann::json & speaker) {
    std::string text = normalize_v3(given), audio;
    if (!speaker.is_null()) {
        const std::string said = trim(speaker.at("text").get<std::string>());
        bool              cjk  = false;
        unicode::for_each(said, [&](char32_t c, size_t, size_t) { cjk |= (c >= 0x3040 && c <= 0x30ff) || (c >= 0x4e00 && c <= 0x9fff); });
        bool ended = false;
        for (const char * mark : { "?", "!", cjk ? "。" : ".", cjk ? "？" : "?", cjk ? "！" : "!" }) ended |= ends_with(said, mark);
        const std::string stop = said.empty() || ended ? "" : cjk ? "。" : ".";
        text                   = said + stop + (said.empty() || cjk ? "" : " ") + text;

        const auto & words = speaker.at("words");
        size_t       count = 0;
        audio              = join(words, "\n", [&](const nlohmann::json & w) {
            const auto & c1 = w.at("c1");
            const auto & c2 = w.at("c2");
            if (c1.size() != c2.size()) throw Error("a word of the speaker has not as many codes of c1 as of c2");
            std::string out = "<|word_start|>" + w.at("word").get<std::string>() + (++count == words.size() ? stop : "") + "<|features|>" + time_tag(w.at("duration").get<double>());
            const auto  features = w.value("features", nlohmann::json::object());
            for (const char * name : { "energy", "spectral_centroid", "pitch" }) out += tag((std::string(name) + "_").c_str(), features.value(name, int64_t(0)));
            out += "<|code|>";
            for (size_t i = 0; i < c1.size(); ++i) out += tag("c1_", c1[i].get<int64_t>()) + tag("c2_", c2[i].get<int64_t>());
            return out + "<|word_end|>";
        });
        audio += "\n<|word_start|>";
    }
    return "<|text_start|>" + text + "<|text_end|>\n<|audio_start|>\n" + audio;
}

class OuteTTS final : public TextToAudioModel {
public:
    explicit OuteTTS(ModelContext & context) : lm_(context.load<CausalLanguageModel>()), tokenizer_(context.tokenizer()), codec_(context.part_or_graph("codec", "codec_decode")) {
        version_ = version_of(context);
        begin_   = tokenizer_->special_token("bos_token").value_or("<|im_start|>") + "\n";
        const auto add = [&](const char * name, int64_t count, size_t book) {
            for (int64_t i = 0; i < count; ++i) {
                if (const auto id = tokenizer_->token_to_id(tag(name, i))) codes_[*id] = { book, i };
            }
        };
        if (version_ == 3) add("c1_", 1025, 0), add("c2_", 1025, 1);
        else add("", 4100, 0);
        defaults_.max_length         = 4096;
        defaults_.do_sample          = true;
        defaults_.temperature        = 0.1;
        defaults_.repetition_penalty = 1.1;
    }

    // 0 when it is not one of them: the names of the architectures are those of language models.
    static int version_of(const ModelContext & context) {
        const auto file = context.source().find("tokenizer.json");
        if (!file) return 0;
        const auto text = file->text();
        const auto has  = [&](const char * token) { return text.find(token) != std::string::npos; };
        return !has("<|audio_start|>") || !has("<|text_start|>") ? 0 : has("<|c1_0|>") ? 3 : has("<|code_start|>") ? 1 : has("<|space|>") ? 2 : 0;
    }

    Prompt prompt(const std::string & given, const TextToAudio::Options & options) const override {
        const std::string text = TextToAudioModel::prompt(given, options).text;
        try {
            return { begin_ + (version_ == 1 ? prompt_v1 : version_ == 2 ? prompt_v2 : prompt_v3)(text, options.speaker), false };
        } catch (const nlohmann::json::exception & e) {
            throw Error(std::string("the speaker is not one of this version of OuteTTS: ") + e.what());
        }
    }

    Audio generate(const ValueMap & tokens, const TextToAudio::Options & options) override {
        const Tensor         ids = tokens.at("input_ids")->to_cpu();
        std::vector<int64_t> prompt(ids.as<int64_t>(), ids.as<int64_t>() + ids.count());
        const auto           chosen = transformers::generate(lm_->decoder(), { std::move(prompt) }, options.with_defaults(defaults_).with_defaults(lm_->defaults())).at(0).ids;

        std::vector<int64_t> books[2];
        for (const int64_t id : chosen) {
            if (const auto it = codes_.find(id); it != codes_.end()) books[it->second.first].push_back(it->second.second);
        }
        const size_t count = version_ == 3 ? std::min(books[0].size(), books[1].size()) : books[0].size();
        if (!count) return { {}, kRate };
        std::vector<int64_t> codes(books[0].begin(), books[0].begin() + static_cast<std::ptrdiff_t>(count));
        if (version_ == 3) codes.insert(codes.end(), books[1].begin(), books[1].begin() + static_cast<std::ptrdiff_t>(count));
        Shape shape{ 1, static_cast<int64_t>(count) };
        if (codec_->session("model").inputs().at(0).shape.size() == 3) shape.insert(shape.begin() + 1, version_ == 3 ? 2 : 1); // codebooks
        Audio       audio = to_audio(*codec_->run("model", { { "codes", make_value(to_integers(DType::i64, shape, codes)) } }).at("waveform"), kRate);
        if (version_ == 3) fade(audio.samples);
        return audio;
    }

private:
    static void fade(std::vector<float> & x) { // 15 ms at both ends
        const size_t length = std::min<size_t>(kRate * 15 / 1000, x.size() / 2);
        for (size_t i = 0; i < length; ++i) {
            const float gain = static_cast<float>(i) / static_cast<float>(length);
            x[i] *= gain;
            x[x.size() - length + i] *= 1 - gain;
        }
    }

    std::unique_ptr<CausalLanguageModel>                       lm_;
    std::shared_ptr<const Tokenizer>                           tokenizer_;
    std::shared_ptr<Model>                                     codec_;
    int                                                        version_;
    std::string                                                begin_;
    std::unordered_map<int64_t, std::pair<size_t, int64_t>>    codes_; // codebook and code
    GenerationOptions                                          defaults_;
};

} // namespace

TFCPP_REGISTER(outetts) {
    registry.add<TextToAudioModel>({
        "outetts",
        [](const ModelContext & c) { return c.has_architecture("ForCausalLM") && OuteTTS::version_of(c) != 0; },
        [](ModelContext & c) { return std::make_unique<OuteTTS>(c); },
    });
}

} // namespace transformers
