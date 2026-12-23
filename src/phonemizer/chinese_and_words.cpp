#include "transformers/phonemizer.h"

#include "utils/unicode.h"

#include <algorithm>

namespace transformers {

Phonemizer chinese_and_words(Phonemizer chinese, Phonemizer words) {
    return [chinese = std::move(chinese), words = std::move(words)](const std::string & text) {
        const unicode::Text characters = unicode::decode(text);
        return std::any_of(characters.begin(), characters.end(), unicode::is_han) ? chinese(text) : words(text);
    };
}

} // namespace transformers
