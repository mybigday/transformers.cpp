#pragma once

#include "math/kernels.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformers::math {

// The tokens that can be next. It begins as the whole vocabulary, which is only scanned and never sorted; after
// the first step that removes tokens, it is a list, mostly a short one. The probability of a token is
// always that among the tokens that are left.
//
// The results are those of the LogitsWarpers of transformers. Each step leaves at least one token.
class Candidates {
public:
    explicit Candidates(const Kernels & kernels = *available_kernels().front()) : kernels_(kernels) {}

    // `logits` must last as long as this is used, and changes. Throws when no token has a finite logit.
    void reset(float * logits, size_t count);

    void temperature(double t);
    void top_k(size_t k);       // the k most likely tokens, and those that are as likely as the last of them
    void top_p(double p);       // the most likely tokens, until they have the probability p together
    void min_p(double p);       // those that are at least p times as likely as the most likely one
    void typical_p(double p);   // like top_p, but beginning with those whose information is closest to the entropy
    void epsilon(double p);     // those with a probability of at least p
    void eta(double p);         // like epsilon, with less when the entropy is high

    // The token at `u` of the way, 0 <= u < 1, through the probabilities.
    uint32_t draw(double u);
    uint32_t most_likely() const;

    std::vector<uint32_t> ids() const; // in order of id

private:
    struct Item {
        float    logit;
        uint32_t id;
        float    key; // the order in which nucleus() takes them, the lowest first
    };

    void   materialize(float threshold); // from the vocabulary to a list of those at or above it
    void   keep_above(double threshold); // a logit; the most likely one stays in any case
    void   nucleus(double p, double total, bool ties);
    double mass();                       // the sum of exp(logit - high_)
    double moment();                     // the sum of exp(logit - high_) * (logit - high_)

    const Kernels &       kernels_;
    float *               logits_ = nullptr;
    size_t                count_  = 0;
    float                 high_   = 0; // the largest logit
    bool                  listed_ = false;
    std::vector<Item>     items_;
    std::vector<uint32_t> found_;
    std::vector<double>   blocks_;
};

} // namespace transformers::math
