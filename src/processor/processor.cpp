#include "transformers/processor.h"

#include "transformers/error.h"

namespace transformers {

ValueMap FeatureExtractor::operator()(const Audio & audio, const FeatureOptions & options) const {
    if (audio.sampling_rate != sampling_rate()) {
        throw Error("the model needs audio at " + std::to_string(sampling_rate()) + " Hz, got " + std::to_string(audio.sampling_rate) + " Hz");
    }
    return extract(audio.samples, options);
}

ValueMap Processor::operator()(const ProcessorInput & input) const {
    if (input.texts.empty() && input.images.empty() && input.audios.empty()) throw Error("the processor got no input");
    if (input.audios.size() > 1) throw Error("the processor takes one audio at a time");
    ValueMap out;
    if (!input.texts.empty()) out = encode_batch(tokenizer(), input.texts, 0, input.add_special_tokens);
    if (!input.images.empty()) out.merge(image_processor()(input.images));
    if (!input.audios.empty()) out.merge(feature_extractor()(input.audios[0]));
    return out;
}

const Tokenizer & Processor::tokenizer() const {
    if (!components_.tokenizer) throw Error("the model has no tokenizer");
    return *components_.tokenizer;
}
const FeatureExtractor & Processor::feature_extractor() const {
    if (!components_.feature_extractor) throw Error("the model has no feature extractor");
    return *components_.feature_extractor;
}
const ImageProcessor & Processor::image_processor() const {
    if (!components_.image_processor) throw Error("the model has no image processor");
    return *components_.image_processor;
}

} // namespace transformers
