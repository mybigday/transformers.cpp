#pragma once

#include "transformers/processor.h"

#include <functional>
#include <initializer_list>

namespace transformers {

// The base of processors that write into the text, for each image or audio, as many tokens as the model makes features
// of it. Takes one text with its images and audios.
class MultimodalProcessor : public Processor {
public:
    using Processor::Processor;

    ValueMap operator()(const ProcessorInput & input) const override;

protected:
    struct Prompt {
        std::string text;
        bool        special_tokens; // whether the tokenizer adds some
    };

    // These add the inputs of the model to `values`, and the tokens to the text. The defaults are for models that do not
    // have images, or audio.
    virtual void add_images(const std::vector<Image> & images, Prompt & prompt, ValueMap & values) const;
    virtual void add_audios(const std::vector<Audio> & audios, Prompt & prompt, ValueMap & values) const;
    virtual void finish(Prompt &) const {} // the last change, also when there is only text

    // A token that a key of processor_config.json, or else of tokenizer_config.json, names
    std::string token(const char * key, const char * fallback) const;
    int64_t     integer(std::initializer_list<const char *> keys, int64_t fallback) const; // of processor_config.json

    // Writes `with(i)` in the place of occurrence i of `token`, of which there must be `count`.
    static void replace_each(std::string & text, const std::string & token, size_t count, const std::function<std::string(size_t)> & with);
};

// The features of several audios as one batch: those of shorter ones have zeros after them, also in the mask.
ValueMap audio_batch(const FeatureExtractor & extractor, const std::vector<Audio> & audios);

std::string repeat(const std::string & text, int64_t times);

// Whole numbers that an image processor returns next to the pixels, such as the sizes of the images
const int64_t * numbers_of(const ValueMap & values, const char * name);
ValuePtr        numbers(Shape shape, const std::vector<int64_t> & values);

} // namespace transformers
