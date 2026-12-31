#include "models/generation/beam_search.h"
#include "models/generation/logits_processors.h"
#include "models/generation/sampler.h"
#include "transformers/decoder.h"
#include "transformers/error.h"

#include <algorithm>
#include <map>
#include <random>

namespace transformers {

namespace {

struct Sequence {
    size_t                 index; // of the prompt
    std::vector<int64_t>   ids;   // prompt included
    size_t                 prompt = 0, limit = 0;
    generation::Processors processors;
    generation::Sampler    sampler;
    bool                   done = false;
};

} // namespace

size_t generation::length_limit(const Decoder & decoder, const Cache & cache, const std::vector<int64_t> & prompt, const GenerationOptions & options) {
    if (prompt.empty()) throw Error("a prompt has no tokens");
    const size_t limit = options.max_new_tokens ? prompt.size() + *options.max_new_tokens : options.max_length ? *options.max_length : prompt.size() + 256;
    const size_t most  = decoder.max_length(), room = decoder.max_length(cache);
    if (most && prompt.size() > most) throw Error("a prompt has " + std::to_string(prompt.size()) + " tokens, but the model takes only " + std::to_string(most));
    if (room && prompt.size() > room) throw Error("a prompt has " + std::to_string(prompt.size()) + " tokens, but the cache has room for only " + std::to_string(room));
    return room ? std::min(limit, room) : limit;
}

std::vector<Generated> generate(const Decoder & decoder, const std::vector<std::vector<int64_t>> & prompts, const GenerationOptions & options, const OnToken & on_token,
                                std::shared_ptr<const Tokenizer> tokenizer, Cache * cache, const ValueMap & context) {
    const StopScope scope(options.stop);
    if (cache && prompts.size() > 1) throw Error("a cache is for one text at a time");
    AutoCache own(false);
    if (!cache) cache = &own;
    if (options.num_beams.value_or(1) > 1) {
        std::vector<Generated> out;
        for (size_t i = 0; i < prompts.size(); ++i) {
            out.push_back(generation::beam_search(decoder, prompts[i], options, *cache, context, tokenizer));
            for (size_t k = 0; on_token && k < out[i].ids.size(); ++k) {
                if (const auto finish = on_token(i, out[i].ids[k])) {
                    out[i].ids.resize(k + 1);
                    out[i].finish = *finish;
                }
            }
        }
        return out;
    }
    const std::vector<int64_t> eos  = options.eos_token_id.value_or(std::vector<int64_t>());
    const uint64_t             seed = options.seed ? *options.seed : static_cast<uint64_t>(std::random_device{}()) << 32 | std::random_device{}();

    std::vector<Generated>                    out(prompts.size());
    std::map<size_t, std::vector<Sequence>>   groups; // that can run together, by length
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto & prompt = prompts[i];
        const size_t limit  = generation::length_limit(decoder, *cache, prompt, options);
        if (limit <= prompt.size()) continue; // nothing to do
        groups[decoder.takes_padding() ? 0 : prompt.size()].push_back(
            { i, prompt, prompt.size(), limit, generation::make_processors(options, { prompt, eos, tokenizer }, limit), generation::Sampler(options, seed, i) });
    }

    const auto run = [&](std::vector<Sequence> & group) {
        const size_t most = decoder.max_batch() ? decoder.max_batch() : group.size();
        for (size_t from = 0; from < group.size(); from += most) {
            Sequence *   sequences = group.data() + from;
            const size_t batch     = std::min(most, group.size() - from);

            size_t longest = 0, capacity = 0;
            for (size_t b = 0; b < batch; ++b) longest = std::max(longest, sequences[b].prompt);
            for (size_t b = 0; b < batch; ++b) capacity = std::max(capacity, longest + sequences[b].limit - sequences[b].prompt);

            std::vector<std::vector<int64_t>> ids;
            for (size_t b = 0; b < batch; ++b) ids.push_back(sequences[b].ids);
            Tensor               logits = decoder.begin(*cache, ids, capacity, context);
            std::vector<int64_t> next(batch);
            for (size_t left = batch; left > 0;) {
                const size_t size = static_cast<size_t>(logits.shape()[1]);
                std::fill(next.begin(), next.end(), eos.empty() ? 0 : eos[0]); // for sequences that are done
                for (size_t b = 0; b < batch; ++b) {
                    Sequence & s = sequences[b];
                    if (s.done) continue;
                    float * row = logits.as<float>() + b * size;
                    for (const auto & p : s.processors) p->process(s.ids, row, size);
                    const int64_t id     = s.sampler.pick(row, size);
                    Generated &   result = out[s.index];

                    std::optional<FinishReason> finish;
                    if (std::find(eos.begin(), eos.end(), id) != eos.end()) {
                        finish = FinishReason::stop;
                    } else {
                        s.ids.push_back(id);
                        result.ids.push_back(id);
                        if (on_token) finish = on_token(s.index, id);
                        if (!finish && s.ids.size() >= s.limit) finish = FinishReason::length;
                    }
                    if (finish) {
                        result.finish = *finish;
                        s.done        = true;
                        --left;
                    }
                    next[b] = id;
                }
                if (left > 0) logits = decoder.step(*cache, next);
            }
        }
    };
    try {
        for (auto & [key, group] : groups) run(group);
    } catch (const Cancelled &) {
        for (auto & [key, group] : groups) {
            for (const auto & s : group) {
                if (!s.done) out[s.index].finish = FinishReason::cancelled;
            }
        }
    }
    return out;
}

} // namespace transformers
