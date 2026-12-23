#include "models/generation/beam_search.h"

#include "math/kernels.h"
#include "models/generation/logits_processors.h"
#include "transformers/error.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace transformers::generation {

namespace {

struct Beam {
    std::vector<int64_t> ids;
    double               score = 0; // the log probability; for complete texts, with the length penalty
    FinishReason         finish = FinishReason::length;
};

struct Next {
    double  score;
    size_t  beam;
    int64_t id;
};

void to_log_probabilities(float * x, size_t n, std::vector<double> & blocks) {
    const math::Kernels & kernels = *math::available_kernels().front();
    const float           high    = kernels.max(x, n);
    if (high == -std::numeric_limits<float>::infinity()) return;
    blocks.assign((n + math::kBlock - 1) / math::kBlock, 0);
    kernels.mass(x, n, high, blocks.data());
    double mass = 0;
    for (const double b : blocks) mass += b;
    const auto total = static_cast<float>(high + std::log(mass));
    for (size_t i = 0; i < n; ++i) x[i] -= total;
}

} // namespace

Generated beam_search(const Decoder & decoder, const std::vector<int64_t> & prompt, const GenerationOptions & options, DecoderCache & cache, const ValueMap & context) {
    using Early = GenerationOptions::EarlyStopping;
    if (options.do_sample.value_or(false)) throw Error("beam search does not work with do_sample; set num_beams to 1");
    if (!options.logits_processors.empty()) throw Error("beam search does not work with logits_processors; set num_beams to 1");
    const size_t               limit   = length_limit(decoder, prompt, options);
    const std::vector<int64_t> eos     = options.eos_token_id.value_or(std::vector<int64_t>());
    const size_t               beams   = *options.num_beams, wanted = std::max<size_t>(2, 1 + eos.size()) * beams;
    const double               penalty = options.length_penalty.value_or(1);
    const Early                early   = options.early_stopping.value_or(Early::no);
    const auto                 changes = make_processors(options, { prompt, eos, nullptr }, limit);
    if (limit <= prompt.size()) return {};

    const auto worse = [](const auto & a, const auto & b) { return a.score > b.score; }; // for best first
    const auto scale = [&](size_t length) { return std::pow(static_cast<double>(length - prompt.size()), penalty); };

    std::vector<Beam>   running{ { prompt } }, done;
    std::vector<double> blocks;
    const auto          text   = [&](const Beam & b, FinishReason finish) { return Generated{ { b.ids.begin() + static_cast<std::ptrdiff_t>(prompt.size()), b.ids.end() }, finish }; };
    Tensor              logits;
    try {
        logits = decoder.begin(cache, { prompt }, limit, context);
    } catch (const Cancelled &) {
        return text(running[0], FinishReason::cancelled);
    }
    for (;;) {
        const auto        size = static_cast<size_t>(logits.shape()[1]);
        std::vector<Next> best; // a heap, with the worst on top
        for (size_t b = 0; b < running.size(); ++b) {
            float * row = logits.as<float>() + b * size;
            to_log_probabilities(row, size, blocks);
            for (const auto & change : changes) change->process(running[b].ids, row, size);
            if (options.renormalize_logits.value_or(false)) to_log_probabilities(row, size, blocks);
            const double before = running[b].score;
            float        least  = -std::numeric_limits<float>::infinity(); // what is not above it cannot be among the best
            const auto   update = [&] {
                if (best.size() == wanted) least = std::nextafter(static_cast<float>(best.front().score - before), -std::numeric_limits<float>::infinity());
            };
            update();
            for (size_t i = 0; i < size; ++i) {
                if (!(row[i] > least)) continue;
                const Next next{ before + row[i], b, static_cast<int64_t>(i) };
                if (best.size() == wanted) {
                    if (next.score <= best.front().score) continue;
                    std::pop_heap(best.begin(), best.end(), worse);
                    best.pop_back();
                }
                best.push_back(next);
                std::push_heap(best.begin(), best.end(), worse);
                update();
            }
        }
        std::sort_heap(best.begin(), best.end(), worse);

        const size_t        length = running[0].ids.size() + 1;
        std::vector<Beam>   next;
        std::vector<size_t> from;
        for (size_t rank = 0; rank < best.size(); ++rank) {
            const auto & [score, beam, id] = best[rank];
            const bool ends = std::find(eos.begin(), eos.end(), id) != eos.end();
            Beam       b{ running[beam].ids, score, ends ? FinishReason::stop : FinishReason::length };
            if (!ends) b.ids.push_back(id);
            if (!ends && length < limit) {
                if (next.size() == beams) continue;
                next.push_back(std::move(b));
                from.push_back(beam);
            } else if (rank < beams && !(early == Early::yes && done.size() == beams)) {
                b.score /= scale(length);
                done.insert(std::upper_bound(done.begin(), done.end(), b, worse), std::move(b));
            }
        }
        if (done.size() > beams) done.resize(beams);
        if (next.empty()) break;
        if (done.size() == beams) {
            const double possible = next[0].score / scale(early == Early::never && penalty > 0 ? limit : length);
            if (early == Early::yes || possible <= done.back().score) break;
        }
        std::vector<int64_t> ids;
        for (const auto & b : next) ids.push_back(b.ids.back());
        decoder.select(cache, from);
        running = std::move(next);
        try {
            logits = decoder.step(cache, ids);
        } catch (const Cancelled &) {
            return text(running[0], FinishReason::cancelled); // the best one so far
        }
    }
    if (done.empty()) throw Error("no token is allowed"); // all had a probability of 0
    return text(done[0], done[0].finish);
}

} // namespace transformers::generation
