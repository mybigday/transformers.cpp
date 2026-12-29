#pragma once

#include "transformers/phonemizer.h"
#include "transformers/tasks.h"
#include "transformers/voices.h"

#include <string>
#include <utility>
#include <vector>

namespace transformers::serve {

// Sets the voice of a request in the options. "default" is what clients get that do not name one. Models without voices take any name, as
// clients have to send one. `sampling_rate` is that of recordings for the pipeline.
void choose_voice(const Voices & voices, const std::string & name, TextToAudio::Options & options, int sampling_rate = 0);

// Which phonemizer reads a text: that of the language, or of the voice, whose first letter is the language for Kokoro, or the first one.
const Phonemizer * phonemizer_for(const std::vector<std::pair<std::string, Phonemizer>> & by_language, const std::string & language, const std::string & voice);

// Divides a long text at the ends of sentences, as models for speech can only say so much at a time.
std::vector<std::string> speech_parts(const std::string & text);

} // namespace transformers::serve
