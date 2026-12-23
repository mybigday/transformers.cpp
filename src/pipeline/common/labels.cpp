#include "pipeline/common/labels.h"

#include "math/softmax.h"
#include "transformers/error.h"
#include "utils/json.h"
#include "utils/string.h"

#include <cstdlib>

namespace transformers {

Labels::Labels(const nlohmann::json & config) {
    const auto * names = find_object(config, "id2label");
    if (!names) return;
    for (const auto & item : names->items()) {
        const size_t id = std::strtoul(item.key().c_str(), nullptr, 10);
        if (id > 1000000 || !item.value().is_string()) continue;
        if (id >= names_.size()) names_.resize(id + 1);
        names_[id] = item.value().get<std::string>();
    }
}

std::string Labels::operator[](size_t id) const { return id < names_.size() && !names_[id].empty() ? names_[id] : "LABEL_" + std::to_string(id); }

std::optional<size_t> Labels::find(const std::string & label) const {
    for (size_t i = 0; i < names_.size(); ++i) {
        if (lowercase_ascii(names_[i]) == lowercase_ascii(label)) return i;
    }
    return std::nullopt;
}

std::vector<Label> best_labels(const Labels & labels, const std::vector<float> & scores, size_t top_k) {
    std::vector<Label> out;
    for (const size_t i : math::top_k(scores, top_k)) out.push_back({ labels[i], scores[i] });
    return out;
}

std::vector<Label> best_labels(const std::vector<std::string> & labels, const std::vector<float> & scores, size_t top_k) {
    std::vector<Label> out;
    for (const size_t i : math::top_k(scores, top_k)) out.push_back({ labels.at(i), scores[i] });
    return out;
}

std::vector<TextInput> sentences(const std::vector<std::string> & labels, const std::string & hypothesis_template) {
    if (labels.empty()) throw Error("this task needs labels to choose from");
    if (hypothesis_template.find("{}") == std::string::npos) throw Error("the hypothesis_template has no {} for the label");
    std::vector<TextInput> out;
    for (const auto & label : labels) out.push_back(replace_text(hypothesis_template, "{}", label));
    return out;
}

} // namespace transformers
