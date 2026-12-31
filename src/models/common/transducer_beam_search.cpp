#include "models/common/transducer_beam_search.h"

#include "math/softmax.h"
#include "transformers/error.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace transformers {

namespace {

// Puts `x` into a list of the best `count`, the best first. Of equal ones the first stays.
template <typename T> void keep_best(std::vector<T> & best, size_t count, const T & x) {
    if (x.score == -std::numeric_limits<double>::infinity()) return; // the graph rules it out
    if (best.size() == count) {
        if (!(x.score > best.back().score)) return;
        best.pop_back();
    }
    best.insert(std::find_if(best.begin(), best.end(), [&](const T & b) { return x.score > b.score; }), x);
}

struct Choice {
    double score;
    size_t token;
};

} // namespace

TransducerBeamSearch::TransducerBeamSearch(TransducerSteps & steps, Options options, TransducerSteps::PredictionPtr start) : steps_(steps), options_(std::move(options)) {
    Text text;
    text.prediction = std::move(start);
    waiting_.push_back({ std::move(text) });
}

// Two ways to the same text are one, which is as likely as both together.
void TransducerBeamSearch::add(Texts & to, Text text) {
    for (Text & t : to) {
        if (t.tokens.size() != text.tokens.size() || !std::equal(t.tokens.begin(), t.tokens.end(), text.tokens.begin(), [](const Token & a, const Token & b) { return a.id == b.id; })) continue;
        const double high = std::max(t.score, text.score), low = std::min(t.score, text.score);
        t.score = high + std::log1p(std::exp(low - high));
        return;
    }
    to.push_back(std::move(text));
}

TransducerBeamSearch::Texts & TransducerBeamSearch::at(size_t frames) {
    if (waiting_.size() <= frames) waiting_.resize(frames + 1);
    return waiting_[frames];
}

void TransducerBeamSearch::go_on(size_t frame, const AlignedSpeechModel::Clock & clock, Texts & texts) {
    const auto & durations = options_.durations;
    const size_t beams     = options_.beams;
    for (size_t round = 0; round <= options_.most && !texts.empty(); ++round) {
        std::stable_sort(texts.begin(), texts.end(), [](const Text & a, const Text & b) { return a.score > b.score; });
        if (texts.size() > beams) texts.resize(beams);
        std::vector<Next> best;
        const auto        take = [&](const std::vector<Next> & all, Texts & stay) {
            for (const Next & n : all) {
                Text       text  = texts[n.text];
                const auto id    = static_cast<int64_t>(n.token);
                text.score       = n.score;
                if (id != options_.blank) {
                    text.hotwords = options_.hotwords.next(text.hotwords, id);
                    text.tokens.push_back({ id, clock.at(frame), clock.at(frame + std::max<size_t>(1, n.duration)) });
                    text.behind = true;
                }
                add(n.duration == 0 ? stay : at(n.duration), std::move(text));
            }
        };
        Texts stay;
        for (size_t t = 0; t < texts.size(); ++t) {
            Text & text = texts[t];
            if (text.behind) {
                text.prediction = steps_.after(*text.prediction, text.tokens.back().id);
                text.behind     = false;
            }
            steps_.score(frame, *text.prediction, scores_);
            auto & tokens = scores_.tokens;
            if (scores_.durations.size() != durations.size()) throw Error("the model does not return a score for each of its durations");
            math::log_softmax(tokens.data(), tokens.size(), blocks_);
            options_.hotwords.add(text.hotwords, tokens.data(), tokens.size(), options_.blank);

            if (durations.empty()) {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    const double score = text.score + tokens[i];
                    if (best.size() < beams || score > best.back().score) keep_best(best, beams, { score, t, i, 1 });
                }
                continue;
            }
            math::log_softmax(scores_.durations.data(), durations.size(), blocks_);
            std::vector<Choice> likely;
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (likely.size() < beams || tokens[i] > likely.back().score) keep_best(likely, beams, { tokens[i], i });
            }
            best.clear();
            for (const Choice & c : likely) {
                for (size_t d = 0; d < durations.size(); ++d) {
                    if (static_cast<int64_t>(c.token) == options_.blank && durations[d] == 0) continue; // a blank always goes on
                    keep_best(best, beams, { text.score + c.score + scores_.durations[d], t, c.token, durations[d] });
                }
            }
            take(best, stay);
        }
        if (durations.empty()) take(best, stay);
        texts = std::move(stay);
    }
    for (Text & t : texts) add(at(1), std::move(t)); // too many tokens in this frame
    texts.clear();
}

void TransducerBeamSearch::decode(size_t begin, size_t end, const AlignedSpeechModel::Clock & clock, std::vector<Token> & tokens) {
    for (size_t t = begin; t < end; ++t) {
        Texts now;
        std::swap(now, at(0));
        try {
            go_on(t, clock, now);
        } catch (...) { // when it is cancelled, for finish()
            for (Text & text : now) add(at(0), std::move(text));
            throw;
        }
        waiting_.erase(waiting_.begin());
    }
    give(tokens);
}

// Moves the tokens that all texts begin with.
void TransducerBeamSearch::give(std::vector<Token> & tokens) {
    const Text * first = nullptr;
    size_t       same  = 0;
    for (const Texts & texts : waiting_) {
        for (const Text & t : texts) {
            if (!first) {
                first = &t;
                same  = t.tokens.size();
            }
            const auto equal = [](const Token & a, const Token & b) { return a.id == b.id && a.start == b.start && a.end == b.end; };
            size_t     n     = 0;
            while (n < same && n < t.tokens.size() && equal(t.tokens[n], first->tokens[n])) ++n;
            // The decoder still has to see the last one.
            same = std::min(n, t.behind ? t.tokens.size() - 1 : t.tokens.size());
        }
    }
    if (same == 0) return;
    const auto count = static_cast<std::ptrdiff_t>(same);
    tokens.insert(tokens.end(), first->tokens.begin(), first->tokens.begin() + count);
    for (Texts & texts : waiting_) {
        for (Text & t : texts) t.tokens.erase(t.tokens.begin(), t.tokens.begin() + count);
    }
}

void TransducerBeamSearch::finish(std::vector<Token> & tokens) {
    Texts done;
    for (Texts & texts : waiting_) {
        for (Text & t : texts) {
            t.score -= options_.hotwords.unfinished(t.hotwords);
            add(done, std::move(t));
        }
    }
    waiting_.clear();
    const auto best = std::max_element(done.begin(), done.end(), [](const Text & a, const Text & b) { return a.score < b.score; });
    if (best != done.end()) tokens.insert(tokens.end(), best->tokens.begin(), best->tokens.end());
}

} // namespace transformers
