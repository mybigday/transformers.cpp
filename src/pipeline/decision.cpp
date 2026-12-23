#include "core/register.h"
#include "transformers/error.h"
#include "transformers/models.h"
#include "utils/string.h"

#include <algorithm>
#include <cmath>

namespace transformers {

namespace {

using Json   = Decision::Json;
using Type   = Decision::Type;
using Answer = Decision::Answer;

const char * name_of(Type type) { return type == Type::choice ? "choice" : type == Type::score ? "score" : "noul"; }

bool blank(const Json & value) { return value.is_null() || (value.is_string() && trim(value.get<std::string>()).empty()); }

std::vector<double> softmax(const std::vector<double> & logits) {
    double top = -INFINITY, sum = 0;
    for (const double x : logits) top = std::max(top, x);
    std::vector<double> out;
    for (const double x : logits) out.push_back(std::exp(x - top));
    for (const double x : out) sum += x;
    for (double & x : out) x /= sum;
    return out;
}

size_t best_of(const std::vector<double> & p) { return static_cast<size_t>(std::max_element(p.begin(), p.end()) - p.begin()); }

double confidence_of(Type type, const std::vector<double> & p, DecisionModel::Traits::Confidence how) {
    const auto   n   = static_cast<double>(p.size());
    const size_t top = best_of(p);
    if (how == DecisionModel::Traits::Confidence::probability) return p[top];
    if (p.size() < 2) return 1;
    if (how == DecisionModel::Traits::Confidence::entropy) {
        double entropy = 0;
        for (const double x : p) entropy -= x > 0 ? x * std::log(x) : 0;
        return std::clamp(1 - entropy / std::log(n), 0.0, 1.0);
    }
    if (type != Type::score) return std::max(0.0, (p[top] - 1 / n) / (1 - 1 / n));
    // How far the levels are from the best one, compared with that of all levels from the middle
    double distance = 0, uniform = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const auto at = static_cast<double>(i);
        distance += p[i] * std::abs(at - static_cast<double>(top));
        uniform += std::abs(at - (n - 1) / 2) / n;
    }
    return std::max(0.0, 1 - distance / uniform);
}

class DecisionMaker final : public Pipeline<Decision> {
public:
    explicit DecisionMaker(ModelContext & context) : model_(context.load<DecisionModel>()) {}

    std::vector<Output> run_batch(const std::vector<Input> & inputs, const Options &) override {
        std::vector<Output> out;
        for (const auto & input : inputs) {
            if (input.questions.empty()) throw Error("there are no questions");
            const auto traits = model_->traits();
            for (const auto & q : input.questions) {
                const std::string where = "questions." + q.name + ": ";
                if (q.options.size() > traits.max_options) throw Error(where + "too many options (" + std::to_string(q.options.size()) + "), the model takes " + std::to_string(traits.max_options));
                if (q.options.empty() || (q.type == Type::choice && q.options.size() < traits.min_options)) throw Error(where + "there must be at least " + std::to_string(traits.min_options) + " options");
                if (q.type == Type::noul && (q.options.size() != 2 || q.options[0].key != "false" || q.options[1].key != "true")) throw Error(where + "the options must be \"false\" and \"true\"");
            }
            const auto scores = model_->score(input);
            Output     result;
            result.input_tokens = scores.input_tokens;
            for (size_t i = 0; i < input.questions.size(); ++i) {
                const auto & q = input.questions[i];
                Answer       a;
                a.name          = q.name;
                a.type          = q.type;
                a.probabilities = scores.probabilities ? scores.options.at(i) : softmax(scores.options.at(i));
                a.choice        = best_of(a.probabilities);
                if (q.type == Type::noul) {
                    a.value = a.probabilities[1];
                } else if (q.type == Type::score) {
                    double sum = 0;
                    size_t median = 0;
                    for (size_t k = 0; k < a.probabilities.size(); ++k) {
                        a.value += static_cast<double>(k) * a.probabilities[k];
                        if (sum < 0.5) median = k;
                        sum += a.probabilities[k];
                    }
                    if (traits.median) a.value = static_cast<double>(median);
                }
                a.confidence = confidence_of(q.type, a.probabilities, traits.confidence);
                result.answers.push_back(std::move(a));
            }
            out.push_back(std::move(result));
        }
        return out;
    }

private:
    std::unique_ptr<DecisionModel> model_;
};

} // namespace

Decision::Input Decision::Input::from_json(const std::string & text) {
    const auto request = Json::parse(text, nullptr, false);
    if (!request.is_object()) throw Error("the request must be a JSON object");
    const auto get = [](const Json & from, const char * key) {
        const auto it = from.find(key);
        return it != from.end() ? *it : Json();
    };
    Input out;
    out.state = get(request, "state");
    if (blank(out.state)) throw Error("\"state\" must be provided");
    const Json questions = get(request, "questions");
    if (!questions.is_object() || questions.empty()) throw Error("\"questions\" must be a non-empty object");
    for (const auto & [id, given] : questions.items()) {
        const auto fail = [&, &name = id](const std::string & message) { return Error("questions." + name + ": " + message); };
        if (!given.is_object()) throw fail("must be an object");
        Question q;
        q.name         = id;
        q.instructions = get(given, "instructions");
        if (blank(q.instructions)) throw fail("\"instructions\" must be provided");
        const Json type = get(given, "type"), criteria = get(given, "criteria");
        if (type == "choice") {
            if (!criteria.is_object() || criteria.empty()) throw fail("\"criteria\" must be a non-empty object");
            for (const auto & [key, description] : criteria.items()) {
                if (key.empty() || !(description.is_null() || description.is_string())) throw fail("option keys must be non-empty, descriptions must be null or text");
                q.options.push_back({ key, description.is_string() && description != "" ? std::optional<std::string>(description.get<std::string>()) : std::nullopt });
            }
        } else if (type == "score") {
            q.type = Type::score;
            if (!criteria.is_array() || criteria.size() < 2 || criteria.size() > 10) throw fail("\"criteria\" must be an array of 2 to 10 levels");
            for (const auto & level : criteria) {
                if (!level.is_string() || blank(level)) throw fail("level descriptions must be non-empty text");
                q.options.push_back({ std::to_string(q.options.size()), level.get<std::string>() });
            }
        } else if (type == "noul") {
            q.type = Type::noul;
            if (!criteria.is_null() && !criteria.is_object()) throw fail("\"criteria\" must be an object");
            q.options = { { "false", std::nullopt }, { "true", std::nullopt } };
            for (const auto & [key, description] : criteria.items()) {
                const bool yes = key == "true" || key == "yes";
                if (!yes && key != "false" && key != "no") throw fail("\"criteria\" may only describe \"false\" and \"true\" (or \"no\" and \"yes\")");
                if (!description.is_null() && !description.is_string()) throw fail("descriptions must be null or text");
                auto & option = q.options[yes ? 1 : 0].description;
                if (description.is_string() && (!option || key == "true" || key == "false")) option = description.get<std::string>();
            }
        } else {
            throw fail("\"type\" must be one of: choice, score, noul");
        }
        out.questions.push_back(std::move(q));
    }
    return out;
}

std::string Decision::Output::to_json(const Input & input) const {
    Json out{ { "answers", Json::object() }, { "usage", { { "input_tokens", input_tokens }, { "output_tokens", 0 } } } };
    for (size_t i = 0; i < answers.size(); ++i) {
        const auto & a       = answers[i];
        const auto & options = input.questions.at(i).options;
        Json         one{ { "type", name_of(a.type) } };
        if (a.type == Type::noul) {
            one["noul"] = a.value;
        } else {
            if (a.type == Type::choice) one["choice"] = options.at(a.choice).key;
            else {
                one["score"] = a.value;
                for (const auto & o : options) one["legend"][o.key] = o.description.value_or("");
            }
            for (size_t k = 0; k < options.size(); ++k) one["probabilities"][options[k].key] = a.probabilities.at(k);
            one["confidence"] = a.confidence;
        }
        out["answers"][a.name] = std::move(one);
    }
    return out.dump();
}

TFCPP_REGISTER(decision) {
    registry.add<Decision>({
        DecisionModel::name,
        [](const ModelContext & c) { return c.supports<DecisionModel>(); },
        [](ModelContext & c) { return std::make_unique<DecisionMaker>(c); },
    });
}

} // namespace transformers
