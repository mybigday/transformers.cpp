#include "transformers/voices.h"

#include "transformers/error.h"
#include "utils/atomic_file.h"
#include "utils/safetensors.h"

#include <cstring>
#include <set>

namespace transformers {

namespace {

constexpr const char * kFormat = "transformers.cpp speaker 1";

std::map<std::string, Tensor> tensors_of(const BlobPtr & file) {
    std::map<std::string, Tensor> out;
    for (const auto & [name, place] : safetensors::contents(*file).places) out.emplace(name, safetensors::read(file, name, place));
    return out;
}

[[noreturn]] void fail(const std::string & why) { throw Error("cannot load the speaker: " + why); }

} // namespace

std::string Speaker::bytes() const {
    std::vector<safetensors::Entry> entries;
    for (const auto & [name, value] : values_) entries.push_back({ name, value.dtype(), value.shape() });
    std::string out = safetensors::header({ { "format", kFormat }, { "model", model_ } }, entries);
    for (const auto & value : values_) out.append(static_cast<const char *>(value.second.data()), value.second.bytes());
    return out;
}

void Speaker::save(const std::filesystem::path & path) const {
    const std::string all = bytes();
    AtomicFile        file(path, true); // a voice is personal
    file.write(all.data(), all.size());
    file.commit();
}

std::shared_ptr<const Speaker> Speaker::load(const BlobPtr & file) {
    try {
        auto metadata = safetensors::contents(*file).metadata;
        if (metadata["format"] != kFormat) throw Error("the file is not one of Speaker::save(), or of another version");
        if (metadata["model"].empty()) throw Error("it does not say which model it is for");
        return std::make_shared<Speaker>(metadata["model"], tensors_of(file));
    } catch (const Error & e) {
        fail(e.what());
    }
}
std::shared_ptr<const Speaker> Speaker::load(const std::filesystem::path & path) { return load(open_file(path)); }

Voices::Voices(const ModelSource & model, const ModelSource * more) {
    static const std::set<std::string> known{ ".bin", ".speaker", ".safetensors", ".wav", ".mp3", ".flac", ".json" };
    const auto                         add = [&](const ModelSource & source, const std::string & dir) {
        for (const auto & file : source.list()) {
            if (file.name.compare(0, dir.size(), dir) != 0 || file.name.find('/', dir.size()) != std::string::npos) continue;
            const std::string name = file.name.substr(dir.size());
            const size_t      dot  = name.rfind('.');
            if (dot == std::string::npos || !dot || !known.count(name.substr(dot))) continue;
            const std::string stem = name.substr(0, dot), extension = name.substr(dot);
            if (extension != ".speaker" && source.contains(dir + stem + ".speaker")) continue;
            files_[stem] = { extension, source.get(file.name) };
        }
    };
    if (auto file = model.find("default_voice.wav")) files_["default"] = { ".wav", std::move(file) };
    add(model, "voices/");
    if (more) add(*more, "");
}

std::vector<std::string> Voices::names() const {
    std::vector<std::string> out;
    for (const auto & file : files_) out.push_back(file.first);
    return out;
}

void Voices::choose(const std::string & name, TextToAudio::Options & options, int sampling_rate, const Decode & decode) const {
    const auto it = files_.find(name);
    if (it == files_.end()) {
        std::string all;
        for (const auto & file : files_) all += (all.empty() ? "" : ", ") + file.first;
        throw Error("there is no voice '" + name + "'" + (all.empty() ? ": the model has none by name" : ", only: " + all));
    }
    const auto & [extension, file] = it->second;
    options.speaker_embeddings.clear();
    options.speaker_audio.reset();
    options.prepared_speaker.reset();
    options.speaker = nullptr;
    if (extension == ".speaker") {
        options.prepared_speaker = Speaker::load(file);
    } else if (extension == ".safetensors") {
        options.prepared_speaker = std::make_shared<Speaker>(std::string(), tensors_of(file));
    } else if (extension == ".bin") {
        options.speaker_embeddings.resize(static_cast<size_t>(file->size() / sizeof(float)));
        if (!options.speaker_embeddings.empty()) file->read(0, options.speaker_embeddings.data(), options.speaker_embeddings.size() * sizeof(float));
    } else if (extension == ".json") {
        options.speaker = nlohmann::json::parse(file->text(), nullptr, false);
        if (!options.speaker.is_object()) throw Error("the voice '" + name + "' is not a JSON object");
    } else {
        if (!sampling_rate) throw Error("the voice '" + name + "' is a recording, and the model does not speak like one");
        if (!decode) throw Error("the voice '" + name + "' is a recording, which cannot be read here: decode it, and set speaker_audio");
        options.speaker_audio = decode(file->text(), sampling_rate);
    }
}

} // namespace transformers
