#include "transformers/stop.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

namespace transformers {

struct StopToken::State {
    std::atomic<bool>                          requested{ false };
    std::mutex                                 mutex; // for what follows
    std::vector<const std::function<void()> *> functions;
};

bool StopToken::requested() const { return state_ && state_->requested; }

StopSource::StopSource() : token_(std::make_shared<StopToken::State>()) {}

void StopSource::request() const {
    auto &                            state = *token_.state_;
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (state.requested.exchange(true)) return;
    for (const auto * function : state.functions) (*function)();
}

StopCallback::StopCallback(StopToken token, std::function<void()> function) : token_(std::move(token)), function_(std::move(function)) {
    if (!token_.possible()) return;
    const std::lock_guard<std::mutex> lock(token_.state_->mutex);
    token_.state_->functions.push_back(&function_);
    if (token_.requested()) function_();
}

StopCallback::~StopCallback() {
    if (!token_.possible()) return;
    const std::lock_guard<std::mutex> lock(token_.state_->mutex);
    auto &                            all = token_.state_->functions;
    all.erase(std::find(all.begin(), all.end(), &function_));
}

namespace {
thread_local const StopToken * g_current = nullptr;
}

StopToken current_stop() { return g_current ? *g_current : StopToken(); }

void throw_if_stopped() {
    if (g_current && g_current->requested()) throw Cancelled();
}

StopScope::StopScope(const StopToken & token) : token_(token), before_(g_current) {
    if (token_.possible()) g_current = &token_;
}

StopScope::~StopScope() { g_current = before_; }

} // namespace transformers
