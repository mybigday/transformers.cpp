#pragma once

#include "transformers/error.h"
#include "transformers/models.h"

namespace transformers {

// The numbers of the voice, as an input of a graph. `shape`: one dimension can be -1.
inline ValuePtr speaker_embeddings(const TextToAudio::Options & options, Shape shape) {
    const auto & voice = options.speaker_embeddings;
    int64_t      known = 1;
    for (const int64_t d : shape) known *= d > 0 ? d : 1;
    const auto count = static_cast<int64_t>(voice.size());
    if (voice.empty()) throw Error("the model needs a voice: set speaker_embeddings");
    for (int64_t & d : shape) {
        if (d < 0) d = count / known;
    }
    if (static_cast<int64_t>(element_count(shape)) != count) throw Error("the model needs speaker_embeddings of another size than " + std::to_string(count));
    return make_value(Tensor::from(DType::f32, std::move(shape), voice));
}

// What a graph returns as audio
inline Audio to_audio(const Value & waveform, int sampling_rate) {
    const Tensor samples = to_float(waveform);
    return { std::vector<float>(samples.as<float>(), samples.as<float>() + samples.count()), sampling_rate };
}

} // namespace transformers
