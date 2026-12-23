// Compares with transformers.js (see pipeline_parity.mjs): pipeline_parity golden.json...
#include "check.h"
#include "ort_library.h"
#include "nlohmann/json.hpp"
#include "transformers/ort.h"
#include "transformers/pipeline.h"

#include <algorithm>
#include <cmath>

using namespace transformers;

int main(int argc, char ** argv) {
    try {
        const auto backend = make_ort_backend(ort_library());
        bool       ok      = argc > 1;
        for (int i = 1; i < argc; ++i) {
            const auto  golden = nlohmann::json::parse(open_file(std::filesystem::u8path(argv[i]))->text());
            const auto  path   = std::filesystem::u8path(golden["model"].get<std::string>());
            LoadOptions options;
            options.dtype = golden["dtype"].get<std::string>();
            std::vector<double>    worst(golden["cases"].size());
            const auto             note = [&](size_t k, double difference) { worst[k] = std::max(worst[k], difference); };
            std::vector<TextInput> texts;
            for (const auto & c : golden["cases"]) texts.emplace_back(c["text"].get<std::string>());
            if (golden["task"] == TextClassification::name) {
                const auto                  p = pipeline<TextClassification>(path, backend, options);
                TextClassification::Options all;
                all.top_k = 0;
                for (size_t k = 0; k < texts.size(); ++k) {
                    const auto labels = p->run(texts[k], all);
                    const auto & expected = golden["cases"][k]["output"];
                    CHECK(labels.size() == expected.size());
                    for (size_t j = 0; j < labels.size(); ++j) {
                        CHECK(labels[j].label == expected[j]["label"]);
                        note(k, std::abs(labels[j].score - expected[j]["score"].get<double>()));
                    }
                }
            } else if (golden["task"] == TextGeneration::name) {
                const auto p = pipeline<TextGeneration>(path, backend, options);
                for (size_t k = 0; k < texts.size(); ++k) {
                    const auto &            c = golden["cases"][k];
                    TextGeneration::Options o;
                    static_cast<GenerationOptions &>(o) = GenerationOptions::from_json(c["options"]);
                    o.do_sample                         = false;
                    o.max_new_tokens                    = 60;
                    const auto out      = p->run(Prompt::chat(nlohmann::json::array({ { { "role", "user" }, { "content", texts[k].text } } }).dump()), o);
                    auto       expected = c["output"].get<std::vector<int64_t>>();
                    if (out.finish == FinishReason::stop && !expected.empty()) expected.pop_back(); // with the token that ends the text
                    CHECK(out.prompt_tokens == c["prompt_tokens"].get<size_t>());
                    if (out.ids == expected) continue;
                    size_t same = 0;
                    while (same < std::min(out.ids.size(), expected.size()) && out.ids[same] == expected[same]) ++same;
                    note(k, 1);
                    std::printf("case %zu %s: %zu of %zu tokens are the same\n", k, c["options"].dump().c_str(), same, expected.size());
                }
            } else {
                const auto                 p = pipeline<FeatureExtraction>(path, backend, options);
                FeatureExtraction::Options o;
                o.pooling   = FeatureExtraction::Pooling::mean;
                o.normalize = true;
                for (size_t k = 0; k < texts.size(); ++k) {
                    const auto   v        = p->run(texts[k], o);
                    const auto & expected = golden["cases"][k]["output"];
                    CHECK(v.count() == expected.size());
                    for (size_t j = 0; j < v.count(); ++j) note(k, std::abs(v.as<float>()[j] - expected[j].get<double>()));
                }
            }
            std::printf("%-20s %-5s largest difference per text:", golden["task"].get<std::string>().c_str(), options.dtype.c_str());
            for (const double w : worst) {
                std::printf(" %.2g", w);
                ok &= w < 1e-5;
            }
            std::printf("\n");
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
