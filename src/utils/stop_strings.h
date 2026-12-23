#pragma once

#include "transformers/error.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace transformers {

// Ends a text that comes in parts before the first stop string. Holds back what could be the beginning of one.
class StopStrings {
public:
    StopStrings() = default;
    explicit StopStrings(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto & stop : stops_) {
            if (stop.empty()) throw Error("a stop string is empty");
        }
    }

    bool stopped() const { return stopped_; }

    // What is certain now. `last`: no more text comes.
    std::string release(const std::string & text, bool last) {
        if (stopped_) return {};
        if (stops_.empty()) return text;
        held_ += text;
        size_t end = held_.size();
        for (const auto & stop : stops_) end = std::min(end, held_.find(stop));
        stopped_ = end < held_.size();
        if (!stopped_ && !last) {
            for (const auto & stop : stops_) {
                for (size_t n = std::min(stop.size() - 1, held_.size()); n > 0; --n) {
                    if (held_.compare(held_.size() - n, n, stop, 0, n) != 0) continue;
                    end = std::min(end, held_.size() - n);
                    break;
                }
            }
        }
        std::string out = held_.substr(0, end);
        held_.erase(0, end);
        return out;
    }

private:
    std::vector<std::string> stops_;
    std::string              held_;
    bool                     stopped_ = false;
};

} // namespace transformers
