#pragma once

#include "nlohmann/json.hpp"
#include "transformers/generation.h"
#include "transformers/pipeline.h"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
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

/// A Cache that a program holds. A call that needs it while another one has it throws; info() can come from any thread at any time.
class HeldCache {
public:
    /// { "implementation": "auto" | "dynamic" | "static", "max_cache_len" }, and the file of one that was saved, or null
    explicit HeldCache(const nlohmann::json & options, BlobPtr file = nullptr);

    nlohmann::json info() const; ///< { "implementation", "length", "reused" } after the last call
    void           save(const std::filesystem::path & path);
    std::string    bytes();
    void           clear();

    /// While it exists, no other call gets the cache.
    class Use {
    public:
        explicit Use(HeldCache & held);
        ~Use();
        Use(const Use &)             = delete;
        Use & operator=(const Use &) = delete;
        const std::shared_ptr<Cache> & cache() const { return held_.cache_; }

    private:
        HeldCache & held_;
    };

private:
    void look();

    std::shared_ptr<Cache> cache_;
    std::atomic<bool>      busy_{ false };
    mutable std::mutex     mutex_; // of info_
    nlohmann::json         info_;
};

class AnyPipeline {
public:
    virtual ~AnyPipeline() = default;

    /// `inputs` is a JSON array, and so is what it returns. Not to be called from several threads at once. With the option
    /// "create_speaker" of text to audio, the inputs are recordings, and each output is {"$data"}: a file for the option "speaker".
    /// "path" also writes it there.
    /// `cache` is for tasks with chats, and one input; others throw.
    virtual Ordered run(const Ordered & inputs, const nlohmann::json & options, Objects & objects, HeldCache * cache = nullptr) = 0;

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
