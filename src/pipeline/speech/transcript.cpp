#include "transcript.h"

#include "math/ctc_alignment.h"
#include "models/common/speech_language.h"
#include "utils/unicode.h"
#include "transformers/error.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>

namespace transformers::speech {

bool all_punctuation(const std::string & s) {
    bool all = !s.empty();
    unicode::for_each(s, [&](char32_t c, size_t, size_t) {
        const bool symbol = (c >= 0x21 && c <= 0x2f) || (c >= 0x3a && c <= 0x40) || (c >= 0x5b && c <= 0x60) || (c >= 0x7b && c <= 0x7e);
        all               = all && (symbol || unicode::is_punctuation(c));
    });
    return all;
}

std::string Decoding::step(int64_t id) {
    if (!space_) return stream_.step(id);
    if (id == *space_) return " ";
    return tokenizer_->is_special(id) ? std::string() : tokenizer_->id_to_token(id);
}

bool Text::add(const std::string & text) {
    if (cancelled_) return false;
    const std::string part = text_.empty() ? trim_left(text) : text;
    if (part.empty()) return true;
    text_ += part;
    cancelled_ = options_.on_text && !options_.on_text(input_, part);
    return !cancelled_;
}

std::string Text::finish() { return trim(text_); }

std::vector<Chunk> words_of(const std::vector<TimedToken> & tokens, Decoding decoding, bool spaces) {
    // The tokens of a character that is in several of them are one part.
    std::vector<Chunk> parts;
    std::optional<double> start;
    const auto add = [&](std::string text, double end) {
        if (!text.empty()) parts.push_back({ std::move(text), *start, end });
        start.reset();
    };
    for (const auto & token : tokens) {
        if (!start) start = token.start;
        std::string text = decoding.step(token.id);
        if (!text.empty()) add(std::move(text), token.end);
    }
    if (start) add(decoding.finish(), tokens.back().end);

    std::vector<Chunk> words;
    bool               own = false; // whether the last word is a Chinese character
    for (auto & part : parts) {
        const std::string text    = trim(part.text);
        const bool        chinese = !text.empty() && is_chinese(unicode::at(text, 0));
        if (words.empty() || !spaces || chinese || own || part.text[0] == ' ' || all_punctuation(text)) {
            words.push_back(std::move(part));
        } else {
            Chunk & word = words.back();
            if (trim(word.text).empty()) word.start = part.start; // it was only a space until now
            word.text += part.text;
            word.end = part.end;
        }
        own = chinese;
    }

    // Punctuation belongs to the word after it or before it. The lists are those of Whisper.
    static const std::string kBefore = "\"'“¡¿([{-", kAfter = "\"'.。,，!！?？:：”)]}、";
    const auto               join    = [](Chunk & to, const Chunk & from, bool before) {
        to.text = before ? from.text + to.text : to.text + from.text;
        (before ? to.start : to.end) = before ? from.start : from.end;
    };
    for (size_t i = words.size(), next = words.size(); i-- > 0;) {
        if (next < words.size() && words[i].text[0] == ' ' && kBefore.find(trim(words[i].text)) != std::string::npos) {
            join(words[next], words[i], true);
            words[i].text.clear();
        } else {
            next = i;
        }
    }
    words.erase(std::remove_if(words.begin(), words.end(), [](const Chunk & w) { return w.text.empty(); }), words.end());
    for (size_t i = 0, next = 1; next < words.size(); ++next) {
        if (words[i].text.back() != ' ' && kAfter.find(words[next].text) != std::string::npos) {
            join(words[i], words[next], false);
            words[next].text.clear();
        } else {
            i = next;
        }
    }
    words.erase(std::remove_if(words.begin(), words.end(), [](const Chunk & w) { return trim(w.text).empty(); }), words.end());
    return words;
}

std::vector<Chunk> segments_of(const std::vector<Chunk> & words) {
    constexpr double   kPause = 1; // second
    std::vector<Chunk> out;
    bool               ended = true;
    for (const auto & word : words) {
        if (ended || word.start - out.back().end > kPause) {
            out.push_back(word);
        } else {
            out.back().text += word.text;
            out.back().end = word.end;
        }
        ended = false;
        for (const std::string mark : { ".", "?", "!", "。", "？", "！" }) {
            ended |= word.text.size() > mark.size() && ends_with(word.text, mark);
        }
    }
    return out;
}

std::vector<Window> windows(size_t samples, size_t unit, int sampling_rate, const Task::Options & options, double length_s, double stride_s) {
    if (options.chunk_length_s < 0 || options.stride_length_s.value_or(0) < 0) throw Error("chunk_length_s and stride_length_s must not be negative");
    if (options.chunk_length_s > 0) {
        length_s = options.chunk_length_s;
        stride_s = length_s / 6;
    }
    stride_s                = options.stride_length_s.value_or(stride_s);
    const auto   units      = [&](double seconds) { return std::max<size_t>(1, static_cast<size_t>(std::llround(seconds * sampling_rate / static_cast<double>(unit)))) * unit; };
    const size_t length     = units(length_s), stride = stride_s > 0 ? units(stride_s) : 0;
    if (samples <= length) return { { 0, samples, 0, samples } };
    if (length <= 2 * stride) throw Error("chunk_length_s must be more than twice stride_length_s");
    std::vector<Window> out;
    for (size_t begin = 0;; begin += length - 2 * stride) {
        const bool   last = begin + length >= samples;
        const size_t end  = last ? samples : begin + length;
        out.push_back({ begin, end, begin ? begin + stride : 0, last ? end : end - stride });
        if (last) return out;
    }
}

std::vector<Window> windows_between_words(const std::vector<float> & samples, size_t length, size_t search, int sampling_rate) {
    if (length == 0 || search >= length) throw Error("the model has an invalid window");
    std::vector<Window> out;
    for (size_t begin = 0; begin < samples.size();) {
        size_t end = samples.size();
        if (end - begin > length) {
            const size_t from = begin + length - search;
            end               = search ? from + math::quietest(samples.data() + from, search, static_cast<size_t>(sampling_rate) / 10) : from;
        }
        out.push_back({ begin, end, begin, end });
        begin = end;
    }
    return out;
}

size_t samples_per_frame(const nlohmann::json & config, const FeatureExtractor & features) {
    const auto & f      = features.config();
    const auto   number = [](const nlohmann::json & c, const char * key) { return static_cast<size_t>(std::max<int64_t>(0, find_integer(c, { key }).value_or(0))); };
    size_t frame = 0;
    if (const auto strides = config.find("conv_stride"); strides != config.end() && strides->is_array() && !f.contains("stride")) {
        frame = 1;
        for (const auto & s : *strides) frame *= s.get<size_t>();
    } else {
        const size_t hop = number(f, "hop_length") ? number(f, "hop_length") : static_cast<size_t>(std::lround(f.value("frame_shift", 10.0) * features.sampling_rate() / 1000));
        const auto * encoder  = find_object(config, "encoder_config");
        const size_t sampling = number(encoder ? *encoder : config, "subsampling_factor");
        const size_t stack    = number(f, "lfr_n") ? number(f, "lfr_n") : number(f, "stride");
        if (!sampling && !stack) return 0;
        frame = hop * std::max<size_t>(1, sampling) * std::max<size_t>(1, stack);
    }
    if (config.value("add_adapter", false)) {
        for (size_t i = 0; i < number(config, "num_adapter_layers"); ++i) frame *= std::max<size_t>(1, number(config, "adapter_stride"));
    }
    return frame;
}

} // namespace transformers::speech
