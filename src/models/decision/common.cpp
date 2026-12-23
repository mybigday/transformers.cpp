#include "models/decision/common.h"

#include "utils/unicode.h"

#include <algorithm>

namespace transformers::decision {

const nlohmann::json * section(const ModelContext & context, const char * name) {
    const auto it = context.config().find(name);
    return it != context.config().end() && it->is_object() && !context.source().contains("decision.json") ? &*it : nullptr;
}

double number(const nlohmann::json & from, const std::string & key, double fallback) {
    const auto it = from.find(key);
    return it != from.end() && it->is_number() ? it->get<double>() : fallback;
}

size_t count(const nlohmann::json & from, const std::string & key, size_t fallback) { return static_cast<size_t>(std::max(number(from, key, static_cast<double>(fallback)), 0.0)); }

const char * name_of(Type type) { return type == Type::choice ? "choice" : type == Type::score ? "score" : "noul"; }

std::string bucket(Type type, size_t options) { return std::string(name_of(type)) + (options <= 2 ? ":2" : options <= 5 ? ":3-5" : options <= 10 ? ":6-10" : ":11+"); }

Ids encode(const Tokenizer & tokenizer, const std::string & text) {
    if (text.empty()) return {};
    EncodeOptions options;
    options.add_special_tokens = false;
    return tokenizer.encode(text, std::nullopt, options).ids;
}

int64_t token_id(const Tokenizer & tokenizer, const std::string & text) {
    const Ids ids = encode(tokenizer, text);
    if (ids.size() != 1) throw Error("the tokenizer has no token '" + text + "'");
    return ids[0];
}

std::string escape_special(const std::string & text) {
    static const unicode::Regex        regex(R"(<\|[A-Za-z0-9_]+\|>)");
    std::vector<unicode::Regex::Match> found;
    unicode::Regex::Matcher(regex).find_all(text, found);
    std::string out;
    size_t      at = 0;
    for (const auto & m : found) {
        out.append(text, at, m.start - at) += "<¦" + text.substr(m.start + 2, m.end - m.start - 4) + "¦>";
        at = m.end;
    }
    return out.append(text, at, std::string::npos);
}

void Graph::set(ValueMap & values, const std::string & input, Shape shape, const Ids & numbers) const {
    for (const auto & in : graphs_->session("model").inputs()) {
        if (in.name == input) values[input] = make_value(to_integers(in.dtype, shape, numbers));
    }
}

Tensor Graph::logits(const ValueMap & values) const { return to_float(*graphs_->run("model", values, { "logits" }).at("logits")); }

ValueMap Graph::batch(const std::vector<Row> & rows, int64_t pad, const char * positions, const char * mask) const {
    size_t length = 0, most = 0;
    for (const auto & row : rows) {
        length = std::max(length, row.ids.size());
        most   = std::max(most, row.positions.size());
    }
    Ids ids, attention, places, used;
    for (const auto & row : rows) {
        append(ids, row.ids);
        ids.resize(ids.size() + length - row.ids.size(), pad);
        attention.insert(attention.end(), row.ids.size(), 1);
        attention.resize(ids.size(), 0);
        append(places, row.positions);
        places.resize(places.size() + most - row.positions.size(), 0);
        used.insert(used.end(), row.positions.size(), 1);
        used.resize(places.size(), 0);
    }
    const auto  count = static_cast<int64_t>(rows.size());
    const Shape tokens{ count, static_cast<int64_t>(length) }, options{ count, static_cast<int64_t>(most) };
    ValueMap    out;
    set(out, "input_ids", tokens, ids);
    set(out, "attention_mask", tokens, attention);
    if (positions) set(out, positions, options, places);
    if (mask) set(out, mask, options, used);
    return out;
}

std::vector<double> pick(const Tensor & logits, size_t row, const Ids & places, double temperature) {
    const auto width = static_cast<size_t>(logits.shape().back());
    if ((row + 1) * width > logits.count()) throw Error("the model returned fewer logits than expected");
    std::vector<double> out;
    for (const int64_t at : places) {
        if (at < 0 || static_cast<size_t>(at) >= width) throw Error("the model returned fewer logits than expected");
        out.push_back(static_cast<double>(logits.as<float>()[row * width + static_cast<size_t>(at)]) / temperature);
    }
    return out;
}

std::vector<double> first_of(const Tensor & logits, size_t row, size_t count, double temperature) {
    Ids places(count);
    for (size_t i = 0; i < count; ++i) places[i] = static_cast<int64_t>(i);
    return pick(logits, row, places, temperature);
}

size_t total_tokens(const std::vector<Graph::Row> & rows) {
    size_t out = 0;
    for (const auto & row : rows) out += row.ids.size();
    return out;
}

} // namespace transformers::decision
