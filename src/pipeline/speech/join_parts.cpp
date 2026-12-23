#include "join_parts.h"

#include <algorithm>
#include <cmath>

namespace transformers::speech {

namespace {

constexpr double kEpsilon = 1e-6;

using Tokens = std::vector<TimedToken>;

double rounded(double seconds) { return std::round(seconds * 100) / 100; }

// Joins transcripts of overlapping audio at the middle of the tokens that they have in common. Tokens before the
// time of those that they are compared to do not count, when times are known.
Tokens join(const std::vector<Tokens> & parts, bool timed) {
    constexpr double kTolerance = 0.1;
    Tokens           out, left = parts.empty() ? Tokens() : parts[0];
    for (size_t p = 1; p < parts.size(); ++p) {
        const Tokens & right = parts[p];
        const size_t   n = left.size(), m = right.size();
        double         best = 0;
        size_t         left_middle = n, right_middle = 0;
        for (size_t shift = 1; shift < n + m; ++shift) { // how much of `right` begins before the end of `left`
            const size_t l = n > shift ? n - shift : 0, r = shift > n ? shift - n : 0, count = std::min(m, shift) - r;
            size_t       same = 0;
            for (size_t i = 0; i < count; ++i) same += left[l + i].id == right[r + i].id && (!timed || left[l + i].start - kTolerance <= right[r + i].start);
            const double score = static_cast<double>(same) / static_cast<double>(shift) + static_cast<double>(shift) / 10000;
            if (same > 1 && score > best) {
                best         = score;
                left_middle  = (l + l + count) / 2;
                right_middle = (r + r + count) / 2;
            }
        }
        if (timed && best == 0 && n > 0) { // nothing in common
            right_middle = static_cast<size_t>(std::find_if(right.begin(), right.end(), [&](const TimedToken & t) { return t.start >= left.back().start; }) - right.begin());
        }
        out.insert(out.end(), left.begin(), left.begin() + static_cast<std::ptrdiff_t>(left_middle));
        left.assign(right.begin() + static_cast<std::ptrdiff_t>(right_middle), right.end());
    }
    out.insert(out.end(), left.begin(), left.end());
    return out;
}

std::string text_of(const Tokenizer & tokenizer, const Tokens & tokens) {
    Decoding    decoding(tokenizer);
    std::string out;
    for (const auto & t : tokens) out += decoding.step(t.id);
    return out + decoding.finish();
}

} // namespace

std::vector<Segment> join_parts(const Tokenizer & tokenizer, const std::vector<Part> & parts, bool words, bool spaces) {
    std::vector<Segment> out;
    std::vector<Tokens>         before;  // of the segment that is open, from the parts until now
    std::optional<double>       begin;   // of that segment
    const auto                  close = [&](double end) {
        const Tokens   tokens = join(before, words);
        Segment s;
        s.chunk = { text_of(tokenizer, tokens), begin.value_or(out.empty() ? 0 : out.back().chunk.end), end };
        if (words) {
            s.words = words_of(tokens, Decoding(tokenizer), spaces);
            for (auto & w : s.words) {
                if (w.end > end && end >= w.start) w.end = end;
            }
        }
        out.push_back(std::move(s));
        before.clear();
        begin.reset();
    };

    double offset = 0;
    bool   skip   = false;
    for (const auto & part : parts) {
        offset -= part.left;
        // Timestamps in the strides belong to the neighbours: those from `last` on, and before `first`.
        const double          first = part.left;
        std::optional<double> last;
        for (size_t i = part.tokens.size(); part.right > 0 && i-- > 0;) {
            const auto & time = part.tokens[i].time;
            if (!time) continue;
            if (last && *time < part.length - part.right - kEpsilon) break;
            last = time;
        }

        Tokens now;
        for (const auto & token : part.tokens) {
            if (!token.time) {
                if (!tokenizer.is_special(token.id)) now.push_back({ token.id, rounded(token.start + offset), rounded(token.end + offset) });
                continue;
            }
            const double time = rounded(*token.time + offset);
            if (last && *token.time >= *last - kEpsilon) {
                skip = true;
            } else if (skip || (!before.empty() && *token.time < first - kEpsilon)) {
                skip = false;
            } else if (!begin) {
                begin = time;
            } else if (time != *begin) { // the same time twice does not end a segment
                before.push_back(std::move(now));
                now.clear();
                close(time);
            }
        }
        offset += part.length - part.right;
        if (!now.empty()) {
            before.push_back(std::move(now));
        } else if (std::all_of(before.begin(), before.end(), [](const Tokens & t) { return t.empty(); })) {
            before.clear();
            begin.reset();
        }
    }
    if (!before.empty()) close(offset); // the last segment has no end of its own
    return out;
}

} // namespace transformers::speech
