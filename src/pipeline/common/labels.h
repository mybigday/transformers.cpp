#pragma once

#include "transformers/tasks.h"

#include <optional>
#include <string>
#include <vector>

namespace transformers {

// The names of the classes that a model tells apart: `id2label` of its config.
class Labels {
public:
    explicit Labels(const nlohmann::json & config);

    std::string           operator[](size_t id) const; // LABEL_<id> when it has no name
    std::optional<size_t> find(const std::string & label) const; // in any case

private:
    std::vector<std::string> names_;
};

// The best `top_k` of all, or all when it is 0, best first.
std::vector<Label> best_labels(const Labels & labels, const std::vector<float> & scores, size_t top_k);
std::vector<Label> best_labels(const std::vector<std::string> & labels, const std::vector<float> & scores, size_t top_k);

// "This is a photo of {}." for each label. Throws when there is no label or no {}.
std::vector<TextInput> sentences(const std::vector<std::string> & labels, const std::string & hypothesis_template);

} // namespace transformers
