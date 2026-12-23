#pragma once

#include <filesystem>
#include <functional>
#include <string>

/// @file
/// Functions for TextToAudio::Options::phonemize, for models that do not read letters. Link transformers::phonemizers.
///
/// ```cpp
/// TextToAudio::Options options;
/// options.phonemize = pinyin("mandarin");                       // Bert-VITS2
/// options.phonemize = phonemis("en-us", "Phonemis/data/en-us"); // Kokoro
/// ```
///
/// Each is a library of its own, which the build can leave out: then the function throws an Error. None of them brings
/// its data, so that an application takes only what it needs, and knows the licenses. Making one of these reads the data;
/// keep the result, which many threads can use at the same time.
namespace transformers {

using Phonemizer = std::function<std::string(const std::string & text)>;

struct PinyinOptions {
    enum class Tones {
        numbers, ///< ni3 hao3 lv4 de5, for Bert-VITS2
        marks,   ///< nǐ hǎo lǜ de
    };
    Tones tones = Tones::numbers;

    /// Writes tones as they are said next to each other: ni2 hao3, bu2 shi4, yi2 ge4. Only for numbers.
    bool sandhi = true;
};

/// The pinyin of Chinese characters, traditional or simplified, with a space between them. The rest of the text stays as it
/// is. By cpp-pinyin; `dictionary` is its directory data/dialects/mandarin (CC BY-SA 4.0).
Phonemizer pinyin(const std::filesystem::path & dictionary, PinyinOptions options = {});

/// For Chinese with words of another language between it: `chinese` for texts with Chinese characters, `words` for others.
/// Bert-VITS2 asks for each on its own, so this reads both: chinese_and_words(pinyin(...), phonemis("en-us", ...)).
Phonemizer chinese_and_words(Phonemizer chinese, Phonemizer words);

struct PhonemisOptions {
    bool small_lexicon = false; ///< for English: half as large, with fewer rare words

    /// For English: uses the kind of each word, as for the two ways to say "read". Its data is from a corpus for
    /// non-commercial use only.
    bool tagger = false;

    /// Phonemis writes some sounds with one letter of its own, as Kokoro wants them: "A" for "eɪ". This writes them in IPA,
    /// for VITS models. It has no signs for long vowels, which those that were trained with eSpeak know.
    bool ipa = false;
};

/// Phonemes by Phonemis, for en-us, en-gb, de, es, fr, hi, it, pl, pt and zh. It also reads numbers, dates and units.
/// `data` is its directory `data/<language>`; the files that are not there are not used, but it needs a lexicon or a model.
Phonemizer phonemis(const std::string & language, const std::filesystem::path & data, PhonemisOptions options = {});

} // namespace transformers
