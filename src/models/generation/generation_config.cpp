#include "transformers/error.h"
#include "transformers/generation.h"

namespace transformers {

namespace {

using Json = nlohmann::json;

void read(const Json & j, size_t & out) { out = j.is_number_integer() && j.get<int64_t>() < 0 ? 0 : j.get<size_t>(); }
void read(const Json & j, double & out) { out = j.get<double>(); }
void read(const Json & j, bool & out) { out = j.get<bool>(); }
void read(const Json & j, int64_t & out) { out = j.get<int64_t>(); }
void read(const Json & j, std::vector<int64_t> & out) { // one id, or a list
    if (j.is_array()) {
        out = j.get<std::vector<int64_t>>();
    } else {
        out = { j.get<int64_t>() };
    }
}
void read(const Json & j, std::vector<std::vector<int64_t>> & out) { out = j.get<std::vector<std::vector<int64_t>>>(); }
void read(const Json & j, GenerationOptions::EarlyStopping & out) {
    using E = GenerationOptions::EarlyStopping;
    out     = j.is_string() ? E::never : j.get<bool>() ? E::yes : E::no;
}
void read(const Json & j, std::pair<size_t, double> & out) { out = { j.at(0).get<size_t>(), j.at(1).get<double>() }; }
void read(const Json & j, std::vector<std::pair<std::vector<int64_t>, double>> & out) {
    for (const auto & item : j) out.emplace_back(item.at(0).get<std::vector<int64_t>>(), item.at(1).get<double>());
}

// All that generation_config.json can set.
template <typename F> void each_field(F && f) {
    using O = GenerationOptions;
    f("max_new_tokens", &O::max_new_tokens);
    f("max_length", &O::max_length);
    f("min_new_tokens", &O::min_new_tokens);
    f("min_length", &O::min_length);
    f("num_beams", &O::num_beams);
    f("length_penalty", &O::length_penalty);
    f("early_stopping", &O::early_stopping);
    f("renormalize_logits", &O::renormalize_logits);
    f("do_sample", &O::do_sample);
    f("temperature", &O::temperature);
    f("top_k", &O::top_k);
    f("top_p", &O::top_p);
    f("min_p", &O::min_p);
    f("typical_p", &O::typical_p);
    f("epsilon_cutoff", &O::epsilon_cutoff);
    f("eta_cutoff", &O::eta_cutoff);
    f("sequence_bias", &O::sequence_bias);
    f("repetition_penalty", &O::repetition_penalty);
    f("no_repeat_ngram_size", &O::no_repeat_ngram_size);
    f("bad_words_ids", &O::bad_words_ids);
    f("forced_bos_token_id", &O::forced_bos_token_id);
    f("forced_eos_token_id", &O::forced_eos_token_id);
    f("exponential_decay_length_penalty", &O::exponential_decay_length_penalty);
    f("suppress_tokens", &O::suppress_tokens);
    f("begin_suppress_tokens", &O::begin_suppress_tokens);
    f("eos_token_id", &O::eos_token_id);
}

} // namespace

GenerationOptions GenerationOptions::from_json(const Json & config) {
    GenerationOptions out;
    each_field([&](const char * name, auto field) {
        const auto it = config.find(name);
        if (it == config.end() || it->is_null()) return;
        try {
            read(*it, (out.*field).emplace());
        } catch (const Json::exception & e) {
            throw Error(std::string("bad '") + name + "' in the generation config: " + e.what());
        }
    });
    if (const auto it = config.find("seed"); it != config.end() && !it->is_null()) {
        if (!it->is_number_integer()) throw Error("bad 'seed' in the generation config: it must be a whole number");
        out.seed = it->get<uint64_t>();
    }
    return out;
}

GenerationOptions GenerationOptions::with_defaults(const GenerationOptions & defaults) const {
    GenerationOptions out = *this;
    each_field([&](const char *, auto field) {
        if (!(out.*field)) out.*field = defaults.*field;
    });
    // One of these replaces the other.
    if (max_length && !max_new_tokens) out.max_new_tokens.reset();
    if (max_new_tokens && !max_length) out.max_length.reset();
    if (!out.seed) out.seed = defaults.seed;
    out.logits_processors.insert(out.logits_processors.begin(), defaults.logits_processors.begin(), defaults.logits_processors.end());
    return out;
}

} // namespace transformers
