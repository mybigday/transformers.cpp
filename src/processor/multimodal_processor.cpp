#include "processor/multimodal_processor.h"

#include "transformers/error.h"
#include "utils/json.h"

#include <algorithm>
#include <cstring>

namespace transformers {

ValueMap MultimodalProcessor::operator()(const ProcessorInput & input) const {
    if (input.texts.empty()) return Processor::operator()(input);
    if (input.texts.size() != 1) throw Error("the processor takes one text at a time");
    ValueMap out;
    Prompt   prompt{ input.texts[0].text, input.add_special_tokens };
    if (!input.images.empty()) add_images(input.images, prompt, out);
    if (!input.audios.empty()) add_audios(input.audios, prompt, out);
    finish(prompt);
    out.merge(encode_batch(tokenizer(), { prompt.text }, 0, prompt.special_tokens));
    return out;
}

void MultimodalProcessor::add_images(const std::vector<Image> &, Prompt &, ValueMap &) const { throw Error("the model does not take images"); }
void MultimodalProcessor::add_audios(const std::vector<Audio> &, Prompt &, ValueMap &) const { throw Error("the model does not take audio"); }

std::string MultimodalProcessor::token(const char * key, const char * fallback) const {
    if (const auto name = string_or(config(), key); !name.empty()) return name;
    if (const auto * object = find_object(config(), key)) return string_or(*object, "content", fallback);
    return tokenizer().special_token(key).value_or(fallback);
}

int64_t MultimodalProcessor::integer(std::initializer_list<const char *> keys, int64_t fallback) const { return find_integer(config(), keys).value_or(fallback); }

void MultimodalProcessor::replace_each(std::string & text, const std::string & token, size_t count, const std::function<std::string(size_t)> & with) {
    std::string out;
    size_t      found = 0, from = 0;
    for (size_t at; (at = text.find(token, from)) != std::string::npos; from = at + token.size()) {
        out.append(text, from, at - from);
        if (found < count) out += with(found);
        ++found;
    }
    if (found != count) throw Error("the prompt has " + std::to_string(found) + " times '" + token + "', but there are " + std::to_string(count) + " images or audios");
    text = out + text.substr(from);
}

ValueMap audio_batch(const FeatureExtractor & extractor, const std::vector<Audio> & audios) {
    std::vector<ValueMap> all;
    std::map<std::string, int64_t> longest;
    for (const auto & audio : audios) {
        all.push_back(extractor(audio));
        for (const auto & value : all.back()) longest[value.first] = std::max(longest[value.first], value.second->shape().at(1));
    }
    if (all.size() == 1) return all[0];
    ValueMap out;
    for (const auto & entry : longest) {
        const std::string & name  = entry.first;
        Shape               shape = all.at(0).at(name)->shape();
        shape[0]                  = static_cast<int64_t>(all.size());
        shape[1]                  = entry.second;
        Tensor       tensor(all[0].at(name)->dtype(), shape);
        const size_t each = tensor.bytes() / all.size();
        for (size_t i = 0; i < all.size(); ++i) {
            const Tensor one = all[i].at(name)->to_cpu();
            std::memcpy(static_cast<char *>(tensor.data()) + i * each, one.data(), one.bytes());
        }
        out[name] = make_value(std::move(tensor));
    }
    return out;
}

std::string repeat(const std::string & text, int64_t times) {
    std::string out;
    if (times > 0) out.reserve(text.size() * static_cast<size_t>(times));
    for (int64_t i = 0; i < times; ++i) out += text;
    return out;
}

const int64_t * numbers_of(const ValueMap & values, const char * name) {
    const auto it = values.find(name);
    if (it == values.end()) throw Error(std::string("the image processor of the model returns no '") + name + "', which its processor needs");
    return it->second->to_cpu().as<int64_t>();
}

ValuePtr numbers(Shape shape, const std::vector<int64_t> & values) { return make_value(Tensor::from(DType::i64, std::move(shape), values)); }

} // namespace transformers
