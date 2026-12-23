#include "transformers/error.h"
#include "transformers/model.h"
#include "utils/json.h"
#include "utils/string.h"

#include <algorithm>

// Makes the processor that the configs of a model name.
namespace transformers {

std::shared_ptr<const Processor> Registry::create_processor(const nlohmann::json & preprocessor_config, const nlohmann::json & processor_config,
                                                            std::shared_ptr<const Tokenizer> tokenizer, const std::string & model_type) const {
    using Json = nlohmann::json;
    // The parts are objects in processor_config.json, or preprocessor_config.json is the one part.
    const auto part = [&](std::initializer_list<const char *> keys) -> const Json & {
        for (const char * key : keys) {
            if (const Json * object = find_object(processor_config, key)) return *object;
        }
        return preprocessor_config;
    };
    const Json & audio = part({ "feature_extractor", "audio_processor" });
    const Json & image = part({ "image_processor" });

    // Image processors were called feature extractors at first, and some names end in "Fast".
    const auto stem = [](std::string name) {
        for (const std::string suffix : { "Fast", "FeatureExtractor", "ImageProcessor" }) {
            if (name.size() > suffix.size()) remove_suffix(name, suffix);
        }
        return name;
    };
    const auto find_image = [&](const std::string & name) {
        const auto it = image_processors_.find(name);
        return it != image_processors_.end() ? it : image_processors_.find(stem(name) + "ImageProcessor");
    };
    // "mobilenet_v2" -> "MobileNetV2ImageProcessor"
    const auto of_model = [&](std::string type) -> std::string {
        type.erase(std::remove_if(type.begin(), type.end(), [](char c) { return c == '_' || c == '-'; }), type.end());
        for (const auto & known : image_processors_) {
            if (lowercase_ascii(stem(known.first)) == type) return known.first;
        }
        return {};
    };

    std::string audio_type = string_or(audio, "feature_extractor_type"), image_type = string_or(image, "image_processor_type");
    if (&audio == &image && !audio_type.empty() && !feature_extractors_.count(audio_type)) {
        // One object for both: the feature extractor may be the old name of the image processor.
        if (image_type.empty() && find_image(audio_type) != image_processors_.end()) image_type = audio_type;
        if (stem(image_type) == stem(audio_type)) audio_type.clear();
    }
    // The first configs did not name it, as there was one for each model.
    if (audio_type.empty() && image_type.empty() && image.contains("do_resize")) image_type = of_model(model_type);
    if (audio_type.empty() && image_type.empty()) throw Error("the model has no processor (preprocessor_config.json or processor_config.json)");

    Processor::Components components;
    components.tokenizer = std::move(tokenizer);
    if (!audio_type.empty()) {
        const auto it = feature_extractors_.find(audio_type);
        if (it == feature_extractors_.end()) throw Error("feature extractor '" + audio_type + "' is not supported");
        components.feature_extractor = it->second(audio);
    }
    if (!image_type.empty()) {
        const auto it = find_image(image_type);
        if (it == image_processors_.end()) throw Error("image processor '" + image_type + "' is not supported");
        // The size of what an image is divided into can be known to the processor only.
        Json own = image;
        for (const Json * from : { &processor_config, &preprocessor_config }) {
            if (const auto size = find_integer(*from, { "spatial_merge_size" }); size && !own.contains("spatial_merge_size")) own["spatial_merge_size"] = *size;
        }
        components.image_processor = it->second(own);
    }

    Json        config = processor_config.is_object() ? processor_config : Json::object();
    std::string type   = string_or(config, "processor_class");
    if (type.empty()) type = string_or(preprocessor_config, "processor_class");
    if (!type.empty()) config["processor_class"] = type;
    if (const auto it = processors_.find(type); it != processors_.end()) return it->second(config, std::move(components));
    return std::make_shared<Processor>(std::move(config), std::move(components));
}

std::shared_ptr<const Processor> load_processor(const ModelSource & source, const Registry & registry, std::shared_ptr<const Tokenizer> tokenizer) {
    if (!tokenizer && source.contains("tokenizer.json")) tokenizer = load_tokenizer(source);
    return registry.create_processor(read_json(source, "preprocessor_config.json"), read_json(source, "processor_config.json"), std::move(tokenizer),
                                     string_or(read_json(source, "config.json"), "model_type"));
}

} // namespace transformers
