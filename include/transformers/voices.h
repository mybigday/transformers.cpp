#pragma once

#include "transformers/backend.h"
#include "transformers/source.h"
#include "transformers/tasks.h"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// @file
/// Voices for text to audio: those that come with a model, and those that a model makes of a recording.
///
/// ```cpp
/// auto speak = pipeline<TextToAudio>("chatterbox-ONNX", make_ort_backend());
///
/// auto amy = speak->create_speaker(recording); // once
/// amy->save("amy.speaker");                    // for a later run of the program: Speaker::load("amy.speaker")
///
/// TextToAudio::Options options;
/// options.prepared_speaker = amy;
/// speak->run("Hello there.", options);
/// ```
namespace transformers {

/// What a model made of a recording. It does not change, so many threads and pipelines can use it.
class Speaker {
public:
    Speaker(std::string model, std::map<std::string, Tensor> values) : model_(std::move(model)), values_(std::move(values)) {}

    /// Which model it is for: the same for all its dtypes. Empty for a file of transformers that comes with a model, which does not say.
    const std::string &                   model() const { return model_; }
    const std::map<std::string, Tensor> & values() const { return values_; } ///< for models

    std::string bytes() const; ///< a file, in the format of safetensors
    void        save(const std::filesystem::path & path) const;

    /// Throws when the file is not one of these. A file on disk must not change as long as the speaker is used.
    static std::shared_ptr<const Speaker> load(const BlobPtr & file);
    static std::shared_ptr<const Speaker> load(const std::filesystem::path & path);

private:
    std::string                   model_;
    std::map<std::string, Tensor> values_;
};

/// The voices of a speech model by name: the files in "voices/" of its repo or GTUF file, and "default", which is default_voice.wav.
/// The name is that of the file without its extension, and that says what it is: `.bin` for Options::speaker_embeddings, `.speaker`
/// for a prepared Speaker, `.safetensors` for one that transformers prepared, `.json` for a speaker of OuteTTS, and `.wav`, `.mp3` or `.flac` for a recording to speak like. When there
/// are a prepared speaker and a recording of one name, it is the first.
class Voices {
public:
    /// Reads a recording, with this sampling rate in the end. The library itself has nothing that does.
    using Decode = std::function<Audio(std::string_view file, int sampling_rate)>;

    Voices() = default;
    /// `more` are files that are not in a directory "voices/". They come before those of the model with the same name.
    explicit Voices(const ModelSource & model, const ModelSource * more = nullptr);

    std::vector<std::string> names() const;
    bool                     empty() const { return files_.empty(); }
    bool                     contains(const std::string & name) const { return files_.count(name) != 0; }

    /// Sets the voice in `options`, instead of the one that is there. Throws when there is none with this name, or when it is a
    /// recording and cannot be read: without `decode`, or when `sampling_rate`, that of the pipeline, is 0.
    void choose(const std::string & name, TextToAudio::Options & options, int sampling_rate = 0, const Decode & decode = {}) const;

private:
    std::map<std::string, std::pair<std::string, BlobPtr>> files_; // name -> extension, file
};

} // namespace transformers
