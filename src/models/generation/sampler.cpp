#include "sampler.h"

#include "transformers/error.h"

namespace transformers::generation {

std::vector<Warper> make_warpers(const GenerationOptions & o) {
    std::vector<Warper> out;
    const auto          check = [](bool ok, const char * what) {
        if (!ok) throw Error(what);
    };
    const double temperature = o.temperature.value_or(1), top_p = o.top_p.value_or(1), min_p = o.min_p.value_or(0), typical_p = o.typical_p.value_or(1),
                 epsilon = o.epsilon_cutoff.value_or(0), eta = o.eta_cutoff.value_or(0);
    const size_t top_k = o.top_k.value_or(50);
    check(temperature > 0, "temperature must be more than 0; for the most likely tokens, set do_sample to false");
    check(top_p >= 0 && top_p <= 1, "top_p must be from 0 to 1");
    check(min_p >= 0 && min_p <= 1, "min_p must be from 0 to 1");
    check(typical_p > 0 && typical_p <= 1, "typical_p must be more than 0 and at most 1");
    check(epsilon >= 0 && epsilon < 1, "epsilon_cutoff must be from 0 to less than 1");
    check(eta >= 0 && eta < 1, "eta_cutoff must be from 0 to less than 1");

    if (temperature != 1) out.push_back([=](math::Candidates & c) { c.temperature(temperature); });
    if (top_k > 0) out.push_back([=](math::Candidates & c) { c.top_k(top_k); });
    if (top_p < 1) out.push_back([=](math::Candidates & c) { c.top_p(top_p); });
    if (min_p > 0) out.push_back([=](math::Candidates & c) { c.min_p(min_p); });
    if (typical_p < 1) out.push_back([=](math::Candidates & c) { c.typical_p(typical_p); });
    if (epsilon > 0) out.push_back([=](math::Candidates & c) { c.epsilon(epsilon); });
    if (eta > 0) out.push_back([=](math::Candidates & c) { c.eta(eta); });
    return out;
}

Sampler::Sampler(const GenerationOptions & options, uint64_t seed, uint64_t stream)
    : do_sample_(options.do_sample.value_or(false)), warpers_(do_sample_ ? make_warpers(options) : std::vector<Warper>()), random_(seed, stream) {}

int64_t Sampler::pick(float * logits, size_t count) {
    candidates_.reset(logits, count);
    if (!do_sample_) return candidates_.most_likely();
    for (const auto & warp : warpers_) warp(candidates_);
    return candidates_.draw(random_.uniform());
}

} // namespace transformers::generation
