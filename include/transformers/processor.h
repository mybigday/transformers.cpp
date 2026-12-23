#pragma once

#include "nlohmann/json.hpp"
#include "transformers/backend.h"
#include "transformers/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

/// @file
/// Processors as in Hugging Face Transformers: a feature extractor turns audio into tensors, an image
/// processor does so for images, and a processor combines these with the tokenizer in the way that a
/// model needs. Which classes a model has is in its preprocessor_config.json and
/// processor_config.json; Registry maps their names to implementations.
namespace transformers {

struct Audio {
    std::vector<float> samples; ///< mono, from -1 to 1
    int                sampling_rate = 0;
};

struct Image {
    int                  width    = 0;
    int                  height   = 0;
    int                  channels = 3; ///< 1: grey, 3: RGB, 4: with alpha
    std::vector<uint8_t> pixels;       ///< from the top left, row by row, the channels of a pixel together
};

/// A part of an image that has a name
struct ImageRegion {
    std::string                            label;
    std::vector<std::pair<double, double>> corners; ///< x and y in pixels: 2 for a box, the top left and the bottom right; else those of a polygon
};

struct FeatureOptions {
    /// For models that see a window of fixed length, such as the 30 seconds of Whisper: whether longer audio is
    /// cut to it.
    bool truncation = true;
    bool padding    = true; ///< whether shorter audio is filled up; models that do not need that make less of it then
};

class FeatureExtractor {
public:
    explicit FeatureExtractor(nlohmann::json config) : config_(std::move(config)) {}
    virtual ~FeatureExtractor() = default;

    /// Throws when the audio does not have sampling_rate().
    ValueMap operator()(const Audio & audio, const FeatureOptions & options = {}) const;

    const nlohmann::json & config() const { return config_; }
    int                    sampling_rate() const { return config_.value("sampling_rate", 16000); }

protected:
    virtual ValueMap extract(const std::vector<float> & samples, const FeatureOptions & options) const = 0;

private:
    nlohmann::json config_;
};

class ImageProcessor {
public:
    explicit ImageProcessor(nlohmann::json config) : config_(std::move(config)) {}
    virtual ~ImageProcessor() = default;

    virtual ValueMap operator()(const std::vector<Image> & images) const = 0;

    /// The width and height that the coordinates of a model are relative to, in pixels of the image. More than that of the
    /// image when the processor adds a border.
    virtual std::pair<double, double> frame(const Image & image) const { return { image.width, image.height }; }

    const nlohmann::json & config() const { return config_; }

private:
    nlohmann::json config_;
};

struct ProcessorInput {
    std::vector<TextInput> texts;
    std::vector<Image>     images;
    std::vector<Audio>     audios;
    bool                   add_special_tokens = true; ///< false for the text of a chat template, which has them
};

class Processor {
public:
    struct Components {
        std::shared_ptr<const Tokenizer>        tokenizer; ///< each is null when the model has none
        std::shared_ptr<const FeatureExtractor> feature_extractor;
        std::shared_ptr<const ImageProcessor>   image_processor;
    };

    Processor(nlohmann::json config, Components components) : config_(std::move(config)), components_(std::move(components)) {}
    virtual ~Processor() = default;

    /// Model inputs for the given data. This class passes each kind of data to the component for it. The classes of
    /// multimodal models take one text with its images and audios, and write as many tokens into the text for each of them
    /// as the model makes features of it.
    virtual ValueMap operator()(const ProcessorInput & input) const;

    /// What the generated tokens say about places in the image, for models that have tokens for that. `prompt` is the text
    /// that this got.
    virtual std::vector<ImageRegion> find_regions(const std::vector<int64_t> & /*ids*/, const std::string & /*prompt*/, const Image &) const { return {}; }

    const nlohmann::json & config() const { return config_; } ///< processor_config.json

    /// These throw when the model has none.
    const Tokenizer &        tokenizer() const;
    const FeatureExtractor & feature_extractor() const;
    const ImageProcessor &   image_processor() const;

private:
    nlohmann::json config_;
    Components     components_;
};

} // namespace transformers
