#pragma once

#include "math/token_candidates.h"
#include "math/random.h"
#include "transformers/generation.h"

#include <functional>

namespace transformers::generation {

using Warper = std::function<void(math::Candidates &)>;

// The steps that narrow down the candidates, in the order of transformers.
std::vector<Warper> make_warpers(const GenerationOptions & options);

// Picks the tokens of one sequence.
class Sampler {
public:
    Sampler(const GenerationOptions & options, uint64_t seed, uint64_t stream);

    int64_t pick(float * logits, size_t count); // changes the logits

private:
    bool                do_sample_;
    std::vector<Warper> warpers_;
    math::Random            random_;
    math::Candidates        candidates_;
};

} // namespace transformers::generation
