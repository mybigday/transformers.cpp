#include "models/generation/logits_processors.h"

#include "transformers/error.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace transformers::generation {

namespace {

using Ids = std::vector<int64_t>;

constexpr float kNever = -std::numeric_limits<float>::infinity();

// The logits of one step. Ids that the model does not have are left out.
struct Logits {
    float * data;
    size_t  count;

    // NOLINTNEXTLINE(clang-analyzer-core.NullPointerArithm): without data, count is 0
    float * find(int64_t id) const { return id >= 0 && static_cast<uint64_t>(id) < count ? data + id : nullptr; }
    void    set(const Ids & ids, float value) const {
        for (const int64_t id : ids) {
            if (float * x = find(id)) *x = value;
        }
    }
    void only(const Ids & ids) const {
        std::fill(data, data + count, kNever);
        set(ids, 0);
    }
};

template <typename F> class Function final : public LogitsProcessor {
public:
    explicit Function(F f) : f_(std::move(f)) {}
    bool only_looks_at_ids() const override { return true; }
    void process(const Ids & ids, float * logits, size_t count) override { f_(ids, Logits{ logits, count }); }

private:
    F f_;
};

// Whether `ids` end with all of `sequence` but its last token.
bool continues(const Ids & ids, const Ids & sequence) {
    const size_t n = sequence.size() - 1;
    return n <= ids.size() && std::equal(sequence.begin(), sequence.end() - 1, ids.end() - static_cast<std::ptrdiff_t>(n));
}

auto sequence_bias(std::vector<std::pair<Ids, double>> biases) {
    for (const auto & b : biases) {
        if (b.first.empty()) throw Error("a sequence of sequence_bias or bad_words_ids is empty");
    }
    return [biases = std::move(biases)](const Ids & ids, const Logits & logits) {
        for (const auto & [sequence, bias] : biases) {
            if (!continues(ids, sequence)) continue;
            if (float * x = logits.find(sequence.back())) *x += static_cast<float>(bias);
        }
    };
}

auto repetition_penalty(double penalty) {
    if (!(penalty > 0)) throw Error("repetition_penalty must be more than 0");
    // Each token once, no matter how often it is there: `seen` has the number of the last call with it.
    return [penalty = static_cast<float>(penalty), seen = std::vector<uint32_t>(), call = uint32_t(0)](const Ids & ids, const Logits & logits) mutable {
        seen.resize(logits.count);
        if (++call == 0) { // after 2^32 calls
            std::fill(seen.begin(), seen.end(), 0);
            call = 1;
        }
        for (const int64_t id : ids) {
            float * x = logits.find(id);
            if (!x || seen[static_cast<size_t>(id)] == call) continue;
            seen[static_cast<size_t>(id)] = call;
            *x = *x < 0 ? *x * penalty : *x / penalty;
        }
    };
}

auto no_repeat_ngram(size_t size) {
    return [size](const Ids & ids, const Logits & logits) {
        if (ids.size() < size) return;
        const auto last = ids.end() - static_cast<std::ptrdiff_t>(size - 1); // what the next token would complete
        for (auto it = ids.begin(); it + static_cast<std::ptrdiff_t>(size) <= ids.end(); ++it) {
            if (!std::equal(last, ids.end(), it)) continue;
            if (float * x = logits.find(it[static_cast<std::ptrdiff_t>(size - 1)])) *x = kNever;
        }
    };
}

} // namespace

Processors make_processors(const GenerationOptions & o, const GenerationContext & context, size_t max_length) {
    Processors out;
    const auto add = [&](auto f) { out.push_back(std::make_shared<Function<decltype(f)>>(std::move(f))); };
    const Ids & prompt = context.prompt;
    const Ids   eos    = context.eos_token_id;

    if (o.sequence_bias && !o.sequence_bias->empty()) add(sequence_bias(*o.sequence_bias));
    if (o.repetition_penalty.value_or(1) != 1) add(repetition_penalty(*o.repetition_penalty));
    if (o.no_repeat_ngram_size.value_or(0) > 0) add(no_repeat_ngram(*o.no_repeat_ngram_size));
    if (o.bad_words_ids) {
        std::vector<std::pair<Ids, double>> never;
        for (const auto & word : *o.bad_words_ids) {
            const bool ends = word.size() == 1 && std::find(eos.begin(), eos.end(), word[0]) != eos.end();
            if (!ends) never.emplace_back(word, -std::numeric_limits<double>::infinity());
        }
        if (!never.empty()) add(sequence_bias(std::move(never)));
    }
    const size_t min_length = std::max(o.min_length.value_or(0), o.min_new_tokens.value_or(0) ? prompt.size() + *o.min_new_tokens : 0);
    if (min_length > prompt.size() && !eos.empty()) {
        add([=](const Ids & ids, const Logits & logits) {
            if (ids.size() < min_length) logits.set(eos, kNever);
        });
    }
    if (o.forced_bos_token_id) {
        add([id = *o.forced_bos_token_id](const Ids & ids, const Logits & logits) {
            if (ids.size() == 1) logits.only({ id });
        });
    }
    if (o.forced_eos_token_id) {
        add([=, last = *o.forced_eos_token_id](const Ids & ids, const Logits & logits) {
            if (ids.size() + 1 == max_length) logits.only(last);
        });
    }
    if (o.exponential_decay_length_penalty) {
        const auto [after, factor] = *o.exponential_decay_length_penalty;
        add([=, start = prompt.size() + after, factor = factor](const Ids & ids, const Logits & logits) {
            if (ids.size() <= start) return;
            for (const int64_t id : eos) {
                if (float * x = logits.find(id)) *x += static_cast<float>(std::abs(static_cast<double>(*x)) * (std::pow(factor, static_cast<double>(ids.size() - start)) - 1));
            }
        });
    }
    if (o.suppress_tokens) {
        add([never = *o.suppress_tokens](const Ids &, const Logits & logits) { logits.set(never, kNever); });
    }
    if (o.begin_suppress_tokens) {
        const size_t begin = prompt.size() + (prompt.size() == 1 && o.forced_bos_token_id ? 1 : 0);
        add([=, never = *o.begin_suppress_tokens](const Ids & ids, const Logits & logits) {
            if (ids.size() == begin) logits.set(never, kNever);
        });
    }
    for (const auto & make : o.logits_processors) {
        if (auto processor = make(context)) out.push_back(std::move(processor));
    }
    return out;
}

} // namespace transformers::generation
