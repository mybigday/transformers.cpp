#include "voices.h"

#include "api_error.h"
#include "media.h"

#include <cstring>
#include <set>

namespace transformers::serve {

namespace {

constexpr int kRecordingRate = 24000; // what Chatterbox takes, the only model with recordings

} // namespace

Voices::Voices(const ModelSource & model, const ModelSource * own) {
    static const std::set<std::string> known{ ".bin", ".wav", ".mp3", ".flac", ".json" };
    const auto                         add = [&](const ModelSource & source, const std::string & dir) {
        for (const auto & file : source.list()) {
            if (file.name.compare(0, dir.size(), dir) != 0 || file.name.find('/', dir.size()) != std::string::npos) continue;
            const std::string name = file.name.substr(dir.size());
            const size_t      dot  = name.rfind('.');
            if (dot == std::string::npos || !dot || !known.count(name.substr(dot))) continue;
            files_[name.substr(0, dot)] = { name.substr(dot), source.get(file.name) };
        }
    };
    if (auto file = model.find("default_voice.wav")) files_["default"] = { ".wav", std::move(file) };
    add(model, "voices/");
    if (own) add(*own, "");
}

void Voices::choose(const std::string & given, TextToAudio::Options & options) const {
    if (files_.empty()) return;
    const std::string name = given.empty() ? "default" : given;
    const auto        it   = files_.find(name);
    if (it == files_.end()) {
        std::string names;
        for (const auto & file : files_) names += (names.empty() ? "" : ", ") + file.first;
        throw ApiError(400, given.empty() ? "'voice' is missing; the model has: " + names : "there is no voice '" + given + "', only: " + names);
    }
    const auto & [extension, file] = it->second;
    const std::string data         = file->text();
    if (extension == ".bin") {
        options.speaker_embeddings.resize(data.size() / sizeof(float));
        std::memcpy(options.speaker_embeddings.data(), data.data(), options.speaker_embeddings.size() * sizeof(float));
    } else if (extension == ".json") {
        options.speaker = nlohmann::json::parse(data);
    } else {
        options.speaker_audio = decode_audio(data, kRecordingRate);
    }
}

const Phonemizer * phonemizer_for(const std::vector<std::pair<std::string, Phonemizer>> & by_language, const std::string & language, const std::string & voice) {
    static const std::map<char, std::string> letters{ { 'a', "en-us" }, { 'b', "en-gb" }, { 'e', "es" }, { 'f', "fr" }, { 'h', "hi" }, { 'i', "it" }, { 'p', "pt" }, { 'z', "zh" } };
    if (by_language.empty()) return nullptr;
    std::string wanted = language;
    if (wanted.empty() && voice.size() > 3 && voice[2] == '_' && letters.count(voice[0])) wanted = letters.at(voice[0]);
    for (const auto & [name, phonemizer] : by_language) {
        if (name == wanted) return &phonemizer;
    }
    if (!language.empty()) throw ApiError(400, "the server has no phonemizer for '" + language + "'");
    return &by_language[0].second;
}

std::vector<std::string> speech_parts(const std::string & text) {
    constexpr size_t         kMost = 300; // in letters. A Chinese character is as long as three.
    std::vector<std::string> out;
    std::string              part;        // not yet too long
    size_t                   length = 0;
    struct {
        size_t bytes = 0, length = 0;
    } sentence, word; // where they last ended in the part
    const auto cut = [&](auto at) {
        out.push_back(part.substr(0, at.bytes));
        part.erase(0, at.bytes);
        length -= at.length;
        // What ended before is gone, and after the end of a sentence there can be more words.
        word.bytes  = word.bytes > at.bytes ? word.bytes - at.bytes : 0;
        word.length = word.bytes ? word.length - at.length : 0;
        sentence    = {};
    };
    for (size_t at = 0; at < text.size();) {
        const auto   first = static_cast<unsigned char>(text[at]);
        const size_t bytes = first < 0x80 ? 1 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
        const std::string c = text.substr(at, bytes);
        at += bytes;
        part += c;
        length += bytes >= 3 ? 3 : 1;
        const bool followed = at >= text.size() || text[at] == ' ' || text[at] == '\n'; // so not in "3.5"
        if (c == "\n" || c == "。" || c == "！" || c == "？" || c == "；" || (followed && (c == "." || c == "!" || c == "?" || c == ";"))) sentence = { part.size(), length };
        if (c == " " || c == "，" || c == "、") word = { part.size(), length };
        if (length < kMost) continue;
        if (sentence.bytes) cut(sentence);
        else if (word.bytes) cut(word);
        else cut(decltype(word){ part.size(), length });
    }
    out.push_back(part);
    std::vector<std::string> filled;
    for (auto & one : out) {
        const size_t from = one.find_first_not_of(" \t\r\n");
        if (from != std::string::npos) filled.push_back(one.substr(from, one.find_last_not_of(" \t\r\n") + 1 - from));
    }
    return filled;
}

} // namespace transformers::serve
