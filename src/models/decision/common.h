#pragma once

#include "transformers/error.h"
#include "transformers/models.h"

#include <string>
#include <utility>
#include <vector>

// What the decision models have in common. Each of them has a prompt of its own; the models and their formats are
// described in https://github.com/nico-martin/open-jev and in the model cards.
namespace transformers::decision {

using Json     = Decision::Json;
using Type     = Decision::Type;
using Question = Decision::Question;
using Ids      = std::vector<int64_t>;

// The section of config.json that says how to use the model; nullptr when there is none. Models with a decision.json are
// not read in this way.
const nlohmann::json * section(const ModelContext & context, const char * name);

double number(const nlohmann::json & from, const std::string & key, double fallback);
size_t count(const nlohmann::json & from, const std::string & key, size_t fallback);

// Texts as they are, other values as JSON
inline std::string text_of(const Json & value) { return value.is_string() ? value.get<std::string>() : value.dump(); }

const char * name_of(Type type);

// "choice:3-5": temperatures depend on the type and on how many options there are.
std::string bucket(Type type, size_t options);

Ids     encode(const Tokenizer & tokenizer, const std::string & text);
int64_t token_id(const Tokenizer & tokenizer, const std::string & text); // of a text that is one token

inline void append(Ids & to, const Ids & from) { to.insert(to.end(), from.begin(), from.end()); }
inline Ids  first(const Ids & ids, size_t count) { return { ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(std::min(count, ids.size())) }; }

// "<|name|>" becomes "<¦name¦>", so that nobody can write a special token.
std::string escape_special(const std::string & text);

// Changes all texts of a value, and those of the keys when `keys`.
template <class F> Json map_texts(const Json & value, F && change, bool keys = false) {
    if (value.is_string()) return change(value.get<std::string>());
    if (!value.is_structured()) return value;
    Json out = value.is_array() ? Json::array() : Json::object();
    if (value.is_array()) {
        for (const auto & item : value) out.push_back(map_texts(item, change, keys));
    } else {
        for (const auto & [key, item] : value.items()) out[keys ? change(key) : key] = map_texts(item, change, keys);
    }
    return out;
}

template <class F> Question map_texts(Question q, F && change, bool keys = false) {
    q.instructions = map_texts(q.instructions, change, keys);
    for (auto & o : q.options) {
        o.key = change(o.key);
        if (o.description) o.description = change(*o.description);
    }
    return q;
}

// One graph from tokens to a logit for each option, or for each token
class Graph {
public:
    explicit Graph(ModelContext & context) : graphs_(context.model({ { "model", "model" } })) {}

    void   set(ValueMap & values, const std::string & input, Shape shape, const Ids & numbers) const; // as the type that the input has
    Tensor logits(const ValueMap & values) const;

    // Sequences with padding on the right, and `positions` of each of them: [sequences, most positions]
    struct Row {
        Ids ids;
        Ids positions;
    };
    ValueMap batch(const std::vector<Row> & rows, int64_t pad, const char * positions = nullptr, const char * mask = nullptr) const;

private:
    std::shared_ptr<Model> graphs_;
};

// Some values of a row, divided by a temperature
std::vector<double> pick(const Tensor & logits, size_t row, const Ids & places, double temperature = 1);
std::vector<double> first_of(const Tensor & logits, size_t row, size_t count, double temperature = 1);

size_t total_tokens(const std::vector<Graph::Row> & rows);

} // namespace transformers::decision
