#pragma once

#include "core/register.h"
#include "tokenizer/decoders/decoder.h"
#include "tokenizer/models/model.h"
#include "tokenizer/normalizers/normalizer.h"
#include "tokenizer/pre_tokenizers/pre_tokenizer.h"
#include "tokenizer/processors/processor.h"

#include <map>
#include <memory>
#include <string>
#include <utility>

namespace transformers::tokenizer {

// What each `type` of a tokenizer.json is, for each stage.
class Registry {
public:
    static const Registry & builtin(); // every TFCPP_REGISTER of this directory

    template <class T> using Factory = T (*)(const json & config);

    void add_normalizer(const char * type, Factory<Normalizer> f) { normalizers_.add(type, f); }
    void add_pre_tokenizer(const char * type, Factory<PreTokenizer> f) { pre_tokenizers_.add(type, f); }
    void add_model(const char * type, Factory<std::unique_ptr<Model>> f) { models_.add(type, f); }
    void add_post_processor(const char * type, Factory<PostProcessor> f) { post_processors_.add(type, f); }
    void add_decoder(const char * type, Factory<Decoder> f) { decoders_.add(type, f); }

    Normalizer             normalizer(const json & config) const { return normalizers_.make(config); }
    PreTokenizer           pre_tokenizer(const json & config) const { return pre_tokenizers_.make(config); }
    std::unique_ptr<Model> model(const json & config, const std::string & type) const { return models_.make(config, type); }
    PostProcessor          post_processor(const json & config) const { return post_processors_.make(config); }
    Decoder                decoder(const json & config) const { return decoders_.make(config); }

private:
    template <class T> struct Types {
        const char *                      stage;
        std::map<std::string, Factory<T>> factories = {};

        void add(const char * type, Factory<T> f) {
            if (!factories.emplace(type, f).second) throw Error(std::string("the ") + stage + " " + type + " is registered twice");
        }
        T make(const json & config) const { return make(config, config.at("type").template get<std::string>()); }
        T make(const json & config, const std::string & type) const {
            // Not skipped, because that would give wrong tokens.
            const auto it = factories.find(type);
            if (it == factories.end()) throw Error(std::string("tokenizer.json has a ") + stage + " that is not supported: " + type);
            return it->second(config);
        }
    };

    Types<Normalizer>             normalizers_{ "normalizer" };
    Types<PreTokenizer>           pre_tokenizers_{ "pre-tokenizer" };
    Types<std::unique_ptr<Model>> models_{ "model" };
    Types<PostProcessor>          post_processors_{ "post-processor" };
    Types<Decoder>                decoders_{ "decoder" };
};

} // namespace transformers::tokenizer
