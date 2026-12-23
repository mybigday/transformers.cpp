#pragma once

#include "transformers/error.h"

#include <functional>
#include <memory>
#include <utility>

/// @file
/// Ends a run before it is done, from any thread:
///
/// ```cpp
/// StopSource stop;
/// options.stop = stop.token();
/// auto answer  = generate->run(prompt, options); // another thread calls stop.request()
/// ```
///
/// This also ends a graph that is running, as soon as the runtime allows it. ONNX Runtime does between two operators. LiteRT does
/// too, but the CPU often runs all of a graph as one. Tasks whose output has a `finish` return what they have until then, with
/// FinishReason::cancelled; others throw Cancelled. The pipeline and its cache can be used again.
namespace transformers {

/// Thrown by a run that was stopped
class TFCPP_THROWN Cancelled : public Error {
public:
    Cancelled() : Error("the run was stopped") {}
};

/// Tells whether to stop. Copies are the same one. Without a source, it never does.
class StopToken {
public:
    StopToken() = default;
    bool requested() const;
    bool possible() const { return state_ != nullptr; }

private:
    friend class StopSource;
    friend class StopCallback;
    struct State;
    explicit StopToken(std::shared_ptr<State> state) : state_(std::move(state)) {}
    std::shared_ptr<State> state_;
};

/// One for each run, or for several that end together. It cannot be taken back.
class StopSource {
public:
    StopSource();
    StopToken token() const { return token_; }
    void      request() const; ///< from any thread
    bool      requested() const { return token_.requested(); }

private:
    StopToken token_;
};

/// @name For those who implement a backend or a model
/// @{

/// Calls a function when a stop is requested, on the thread that does, or at once when it was already. The function must be short, and
/// must not use the token. It is not running any more when this is gone.
class StopCallback {
public:
    StopCallback(StopToken token, std::function<void()> function);
    ~StopCallback();
    StopCallback(const StopCallback &)             = delete;
    StopCallback & operator=(const StopCallback &) = delete;

private:
    StopToken             token_;
    std::function<void()> function_;
};

/// That of the pipeline which runs on this thread. A Session looks at it, so that models need not pass it on.
StopToken current_stop();

/// Throws Cancelled when the current one is requested.
void throw_if_stopped();

/// Makes a token the current one, for as long as this exists. One without a source changes nothing.
class StopScope {
public:
    explicit StopScope(const StopToken & token);
    ~StopScope();
    StopScope(const StopScope &)             = delete;
    StopScope & operator=(const StopScope &) = delete;

private:
    StopToken         token_;
    const StopToken * before_;
};

/// @}

} // namespace transformers
