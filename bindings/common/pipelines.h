#pragma once

#include "nlohmann/json.hpp"
#include "transformers/pipeline.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>

// The pipelines for languages that are not C++. Inputs, options and outputs are JSON, with the names that transformers uses. What
// is large stays outside: {"$data": id, "size": bytes} stands for the bytes of a typed array, and {"$tensor": id} for a tensor.
namespace transformers::bindings {

using Ordered = nlohmann::ordered_json; // decisions show their questions to the model in this order

/// What the JSON of one call leaves outside
class Objects {
public:
    virtual ~Objects() = default;

    virtual BlobPtr        read(const Ordered & data)                                   = 0; ///< of {"$data", "size"}
    virtual nlohmann::json write(DType dtype, const void * data, size_t count)          = 0; ///< makes {"$data"}
    virtual nlohmann::json write(const Tensor & tensor)                                 = 0; ///< makes {"$tensor"}
    virtual bool           on_text(int callback, size_t input, const std::string & text) = 0; ///< false ends the output

    /// Files that the binding can read by itself: {"$file": path}
    virtual Image image_file(const Ordered & file);
    virtual Audio audio_file(const Ordered & file, int sampling_rate);
    virtual BlobPtr file(const Ordered & file); ///< the bytes of another one
    virtual Audio decode_audio(std::string_view file, int sampling_rate); ///< of a recording that comes with a model
};

class AnyPipeline {
public:
    virtual ~AnyPipeline() = default;

    /// `inputs` is a JSON array, and so is what it returns. Not to be called from several threads at once. With the option
    /// "create_speaker" of text to audio, the inputs are recordings, and each output is {"$data"}: a file for the option "speaker".
    /// "path" also writes it there.
    ///
    /// Tasks with the option "reuse_cache" keep one cache, and these options are for it, without inputs: "save_cache": true returns
    /// {"$data"}, or nothing with "path", where it is written instead; "load_cache" is {"$data", "size"} or {"$file"}, and what it has
    /// must be of the same model; "clear_cache": true frees it. The outputs of "reuse_cache" have "cached_tokens".
    virtual Ordered run(const Ordered & inputs, const nlohmann::json & options, Objects & objects) = 0;

    /// For voice activity detection; other tasks throw.
    virtual std::unique_ptr<VoiceActivityDetection::Stream> stream(int sampling_rate, const nlohmann::json & options);
};

/// `options`: { "dtype", "subfolder", "graph_dtypes" } and those of session_options()
std::unique_ptr<AnyPipeline> make_pipeline(const std::string & task, ModelSourcePtr model, std::shared_ptr<Backend> backend, const nlohmann::json & options,
                                           std::map<std::string, ModelSourcePtr> parts);

/// { "providers": [{ "name", "options" }], "config": { ... }, "intra_op_threads" }
SessionOptions session_options(const nlohmann::json & options);

VoiceActivityDetection::Options vad_options(const nlohmann::json & options);

/// Gives float32 samples to a stream, or ends the audio when there are none. Returns { "events": [{ "type": "start" | "speech" | "end",
/// "probability", "samples", "segment" }], "speaking", "time", "probability" }.
nlohmann::json push_json(VoiceActivityDetection::Stream & stream, const BlobPtr & samples, Objects & objects);

/// The text that the model gets for a chat: [message, ...], or { "messages", "tools", "add_generation_prompt", ... }
std::string chat_text(const ModelSource & model, const Ordered & chat);

} // namespace transformers::bindings
