#pragma once

#include "transformers/phonemizer.h"
#include "transformers/source.h"
#include "transformers/tasks.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace transformers::serve {

// The voices that a speech model can have: files in "voices/" of its repo and in a directory of the user. A .bin file has the
// numbers of one, .wav, .mp3 or .flac is a recording to speak like, and .json is a speaker of OuteTTS. "default" is
// default_voice.wav of the repo.
class Voices {
public:
    Voices() = default;
    Voices(const ModelSource & model, const ModelSource * own);

    // Sets the voice in the options. Models without voices take any name, as clients have to send one.
    void choose(const std::string & name, TextToAudio::Options & options) const;

private:
    std::map<std::string, std::pair<std::string, BlobPtr>> files_; // name -> extension, file
};

// Which phonemizer reads a text: that of the language, or of the voice, whose first letter is the language for Kokoro, or the first one.
const Phonemizer * phonemizer_for(const std::vector<std::pair<std::string, Phonemizer>> & by_language, const std::string & language, const std::string & voice);

// Divides a long text at the ends of sentences, as models for speech can only say so much at a time.
std::vector<std::string> speech_parts(const std::string & text);

} // namespace transformers::serve
