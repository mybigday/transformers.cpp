#pragma once

#include "transformers/backend.h"
#include "transformers/stop.h"
#include "transformers/tasks.h"

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

/// @file
/// Runs a task with any model that supports it:
///
/// ```cpp
/// auto classify = pipeline<TextClassification>("model.gtuf", make_ort_backend());
/// auto labels   = classify->run("I love this!");
/// ```
///
/// To add models or tasks, see registry.h.
namespace transformers {

/// Tasks that can also follow an audio while it comes have a Task::Stream.
template <class Task, class = void> class Streams {};
template <class Task> class Streams<Task, std::void_t<typename Task::Stream>> {
public:
    /// Throws when the model does not know the sampling rate. Several can be used at the same time, also with run().
    virtual std::unique_ptr<typename Task::Stream> stream(int sampling_rate, const typename Task::Options & options = {}) = 0;

protected:
    ~Streams() = default;
};

/// Text to audio can also prepare a voice.
template <class Task> class Speakers {};
template <> class Speakers<TextToAudio> {
public:
    /// What the model makes of a recording, for TextToAudio::Options::prepared_speaker. It can be used many times, saved, and used
    /// with every dtype of the same model (voices.h). Throws when the model does not speak like a recording. As run(), not to be called
    /// from several threads at once.
    virtual std::shared_ptr<const Speaker> create_speaker(const Audio & recording, const StopToken & stop = {});

    virtual int speaker_sampling_rate() const { return 0; } ///< that recordings must have; 0 when the model takes none

protected:
    ~Speakers() = default;
};

template <class Task> class Pipeline : public Streams<Task>, public Speakers<Task> {
public:
    using Input   = typename Task::Input;
    using Options = typename Task::Options;
    using Output  = typename Task::Output;

    virtual ~Pipeline() = default;

    /// One output for each input. Throws when the model does not support an option. Not to be called
    /// from several threads at once. `options.stop` ends it early (stop.h).
    std::vector<Output> run_batch(const std::vector<Input> & inputs, const Options & options = {}) {
        const StopScope scope(stop_of(options, 0));
        return run_all(inputs, options);
    }

    Output run(const Input & input, const Options & options = {}) { return std::move(run_batch({ input }, options).at(0)); }

protected:
    virtual std::vector<Output> run_all(const std::vector<Input> & inputs, const Options & options) = 0;

private:
    // Tasks of others may have no such option.
    template <class O> static auto      stop_of(const O & options, int) -> decltype(StopToken(options.stop)) { return options.stop; }
    template <class O> static StopToken stop_of(const O &, long) { return {}; }
};

struct LoadOptions {
    std::string    dtype;              ///< "fp32", "q8", "q4", ...; empty: fp32, or else what the model has
    std::string    subfolder = "onnx"; ///< of the graphs
    SessionOptions session;

    /// The dtype of single graphs, by file name without the suffix: { { "decoder_model_merged", "q4" } }
    std::map<std::string, std::string> graph_dtypes;

    /// Other models that this one needs and does not come with, such as { "codec", ... } for OuteTTS: what makes sound of
    /// the codes that it chooses. Not needed when the model has the codec as its graph "codec_decode".
    std::map<std::string, ModelSourcePtr> parts;
};

class Registry;

/// `registry` defaults to the built-in models.
template <class Task>
std::unique_ptr<Pipeline<Task>> pipeline(ModelSourcePtr model, std::shared_ptr<Backend> backend, const LoadOptions & options = {},
                                         const Registry * registry = nullptr);

template <class Task>
std::unique_ptr<Pipeline<Task>> pipeline(const std::filesystem::path & model, std::shared_ptr<Backend> backend, const LoadOptions & options = {},
                                         const Registry * registry = nullptr) {
    return pipeline<Task>(open_model(model), std::move(backend), options, registry);
}

} // namespace transformers

#include "transformers/registry.h"
