#include "math/ctc_alignment.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace transformers::math {

std::vector<Span> ctc_align(const float * scores, size_t frames, size_t classes, const std::vector<size_t> & labels) {
    size_t least = labels.size();
    for (size_t i = 1; i < labels.size(); ++i) least += labels[i] == labels[i - 1]; // a blank must be between them
    if (labels.empty() || frames < least) return {};

    // The states are blank, label, blank, label, ..., blank. A path stays, goes on by one, or leaves out a blank.
    constexpr float      kNever = -std::numeric_limits<float>::infinity();
    const size_t         states = 2 * labels.size() + 1;
    std::vector<uint8_t> steps(frames * states);
    std::vector<float>   best(states, kNever);
    best[0] = 0;
    for (size_t t = 0; t < frames; ++t) {
        const float * row  = scores + t * classes;
        uint8_t *     step = steps.data() + t * states;
        // From the end, as each state needs the last values of those before it.
        for (size_t s = states; s-- > 0;) {
            const bool   label = s % 2;
            const size_t i     = s / 2;
            uint8_t      by    = s && best[s - 1] > best[s] ? 1 : 0;
            if (label && i && labels[i] != labels[i - 1] && best[s - 2] > best[s - by]) by = 2;
            best[s] = best[s - by] + row[label ? labels[i] : 0];
            step[s] = by;
        }
    }
    size_t state = states - 1;
    if (best[state - 1] >= best[state]) --state;
    std::vector<Span> out(labels.size());
    for (size_t t = frames; t-- > 0;) {
        if (state % 2) {
            Span & span = out[state / 2];
            if (!span.end) span.end = t + 1;
            span.begin = t;
        }
        state -= steps[t * states + state];
    }
    return out;
}

bool refine_boundaries(std::vector<double> & positions, const float * logits, size_t frames, const BoundaryOptions & options) {
    if (positions.empty() || !frames) return true;
    const double kNever = -std::numeric_limits<double>::infinity();
    struct Column {
        size_t              low;
        std::vector<size_t> from; // the position of the boundary before it
    };
    std::vector<Column> columns;
    std::vector<double> last, scores;
    for (size_t i = 0; i < positions.size(); ++i) {
        const bool   end  = i % 2;
        const auto   low  = static_cast<size_t>(std::max(0.0, std::floor(positions[i] - options.window)));
        const auto   high = static_cast<size_t>(std::min(static_cast<double>(frames), std::ceil(positions[i] + options.window)));
        const size_t gap  = end ? options.min_duration : 0;
        if (high < low) return false;
        scores.assign(high - low + 1, kNever);
        Column column{ low, std::vector<size_t>(scores.size()) };
        double best = i ? kNever : 0;
        size_t from = 0, next = 0; // `next`: the first of the last column that has not been looked at
        for (size_t p = low; p <= high; ++p) {
            for (; i && next < last.size() && columns.back().low + next + gap <= p; ++next) {
                if (last[next] < best) continue;
                best = last[next];
                from = columns.back().low + next;
            }
            const double x      = logits[2 * std::min(p, frames - 1) + (end ? 1 : 0)];
            scores[p - low]      = best + std::min(x, 0.0) - std::log1p(std::exp(-std::abs(x))) - options.penalty * std::abs(static_cast<double>(p) - positions[i]);
            column.from[p - low] = from;
        }
        if (std::all_of(scores.begin(), scores.end(), [kNever](double s) { return s == kNever; })) return false;
        columns.push_back(std::move(column));
        last.swap(scores);
    }
    size_t at = columns.back().low + static_cast<size_t>(std::max_element(last.begin(), last.end()) - last.begin());
    for (size_t i = positions.size(); i-- > 0;) {
        positions[i] = static_cast<double>(at);
        at           = columns[i].from[at - columns[i].low];
    }
    return true;
}

size_t quietest(const float * samples, size_t count, size_t window) {
    if (!window || count <= window) return count / 2;
    double least = std::numeric_limits<double>::infinity();
    size_t out   = 0;
    for (size_t begin = 0; begin + window <= count; begin += window) {
        double energy = 0;
        for (size_t i = begin; i < begin + window; ++i) energy += static_cast<double>(samples[i]) * samples[i];
        if (energy >= least) continue;
        least = energy;
        out   = begin;
    }
    return out;
}

} // namespace transformers::math
