#include "models/common/speech_language.h"

#include "transformers/error.h"
#include "utils/string.h"
#include "utils/unicode.h"

#include <algorithm>
#include <iterator>

namespace transformers {

namespace {

struct Language {
    const char * code;
    const char * name;
};

const Language kLanguages[] = {
    { "en", "english" }, { "zh", "chinese" }, { "de", "german" }, { "es", "spanish" }, { "ru", "russian" }, { "ko", "korean" },
    { "fr", "french" }, { "ja", "japanese" }, { "pt", "portuguese" }, { "tr", "turkish" }, { "pl", "polish" }, { "ca", "catalan" },
    { "nl", "dutch" }, { "ar", "arabic" }, { "sv", "swedish" }, { "it", "italian" }, { "id", "indonesian" }, { "hi", "hindi" },
    { "fi", "finnish" }, { "vi", "vietnamese" }, { "he", "hebrew" }, { "uk", "ukrainian" }, { "el", "greek" }, { "ms", "malay" },
    { "cs", "czech" }, { "ro", "romanian" }, { "da", "danish" }, { "hu", "hungarian" }, { "ta", "tamil" }, { "no", "norwegian" },
    { "th", "thai" }, { "ur", "urdu" }, { "hr", "croatian" }, { "bg", "bulgarian" }, { "lt", "lithuanian" }, { "la", "latin" },
    { "mi", "maori" }, { "ml", "malayalam" }, { "cy", "welsh" }, { "sk", "slovak" }, { "te", "telugu" }, { "fa", "persian" },
    { "lv", "latvian" }, { "bn", "bengali" }, { "sr", "serbian" }, { "az", "azerbaijani" }, { "sl", "slovenian" }, { "kn", "kannada" },
    { "et", "estonian" }, { "mk", "macedonian" }, { "br", "breton" }, { "eu", "basque" }, { "is", "icelandic" }, { "hy", "armenian" },
    { "ne", "nepali" }, { "mn", "mongolian" }, { "bs", "bosnian" }, { "kk", "kazakh" }, { "sq", "albanian" }, { "sw", "swahili" },
    { "gl", "galician" }, { "mr", "marathi" }, { "pa", "punjabi" }, { "si", "sinhala" }, { "km", "khmer" }, { "sn", "shona" },
    { "yo", "yoruba" }, { "so", "somali" }, { "af", "afrikaans" }, { "oc", "occitan" }, { "ka", "georgian" }, { "be", "belarusian" },
    { "tg", "tajik" }, { "sd", "sindhi" }, { "gu", "gujarati" }, { "am", "amharic" }, { "yi", "yiddish" }, { "lo", "lao" },
    { "uz", "uzbek" }, { "fo", "faroese" }, { "ht", "haitian creole" }, { "ps", "pashto" }, { "tk", "turkmen" }, { "nn", "nynorsk" },
    { "mt", "maltese" }, { "sa", "sanskrit" }, { "lb", "luxembourgish" }, { "my", "myanmar" }, { "bo", "tibetan" }, { "tl", "tagalog" },
    { "mg", "malagasy" }, { "as", "assamese" }, { "tt", "tatar" }, { "haw", "hawaiian" }, { "ln", "lingala" }, { "ha", "hausa" },
    { "ba", "bashkir" }, { "jw", "javanese" }, { "su", "sundanese" }, { "yue", "cantonese" },
};

const Language kOtherNames[] = {
    { "my", "burmese" }, { "ca", "valencian" }, { "nl", "flemish" }, { "ht", "haitian" }, { "lb", "letzeburgesch" }, { "ps", "pushto" },
    { "pa", "panjabi" }, { "ro", "moldavian" }, { "ro", "moldovan" }, { "si", "sinhalese" }, { "es", "castilian" }, { "zh", "mandarin" },
};

} // namespace

std::string speech_language(const std::string & language) {
    std::string wanted;
    for (const char c : language) wanted += c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
    if (const auto name = tag_name(wanted)) wanted = *name;
    for (const auto & l : kLanguages) {
        if (wanted == l.code || wanted == l.name) return l.code;
    }
    for (const auto & l : kOtherNames) {
        if (wanted == l.name) return l.code;
    }
    throw Error("Whisper does not know the language '" + language + "'");
}

bool is_chinese(char32_t c) { return (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0x20000 && c <= 0x3ffff); }

bool has_spaces(const std::string & language, const std::string & text) {
    static const std::string kWithout[] = { "zh", "yue", "ja", "th", "lo", "my" };
    if (!language.empty()) return std::find(std::begin(kWithout), std::end(kWithout), language) == std::end(kWithout);
    size_t letters = 0, east_asian = 0;
    unicode::for_each(text, [&](char32_t c, size_t, size_t) {
        const bool kana = c >= 0x3040 && c <= 0x30ff;
        east_asian += kana || is_chinese(c);
        letters += unicode::is_word(c) && !unicode::is_number(c);
    });
    return 2 * east_asian <= letters;
}

} // namespace transformers
