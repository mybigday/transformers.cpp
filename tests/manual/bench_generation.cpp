// The time to choose a token from random logits. bench_generation.py in fixtures/generation does the same with transformers.
#include "math/token_candidates.h"
#include "math/kernels.h"
#include "math/random.h"
#include "nlohmann/json.hpp"
#include "models/generation/sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

using namespace transformers;

int main() {
    for (const size_t size : { 49152, 262144 }) {
        math::Random       random(1, 0);
        std::vector<float> logits(size), copy;
        // Like those of a model: normal, and a few that stand out.
        for (auto & x : logits) x = static_cast<float>(std::sqrt(-2 * std::log(1 - random.uniform())) * std::cos(6.283185307179586 * random.uniform()) * 2.5);
        for (int i = 0; i < 40; ++i) logits[random.next() % size] = static_cast<float>(10 + 8 * random.uniform());
        for (const char * text : { R"({"do_sample": false})", R"({"do_sample": true, "top_k": 0})", R"({"do_sample": true})", R"({"do_sample": true, "top_k": 0, "top_p": 0.95})",
                                   R"({"do_sample": true, "top_k": 64, "top_p": 0.95, "temperature": 0.7})", R"({"do_sample": true, "top_k": 0, "min_p": 0.05})",
                                   R"({"do_sample": true, "top_k": 0, "typical_p": 0.95})" }) {
            generation::Sampler sampler(GenerationOptions::from_json(nlohmann::json::parse(text)), 1, 0);
            std::vector<double> times;
            for (int i = 0; i < 300; ++i) {
                copy             = logits;
                const auto start = std::chrono::steady_clock::now();
                sampler.pick(copy.data(), copy.size());
                times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            }
            std::nth_element(times.begin(), times.begin() + 150, times.end());
            std::printf("%7zu %-72s %8.1f us\n", size, text, times[150]);
        }
    }
}
