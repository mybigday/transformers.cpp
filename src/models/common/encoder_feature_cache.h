#pragma once

#include "transformers/generation.h"
#include "transformers/model.h"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace transformers {

// What the encoders made of the images and audio of a prompt. The next turn of a chat has them again, and only new ones run.
// Those that a prompt does not have any more are forgotten.
struct DecoderCache::Features {
    using Key = std::array<uint64_t, 2>;
    struct Entry { // things that ran together
        std::vector<Key> things;
        Tensor           rows; // [features, size]
    };
    std::shared_ptr<const Model>              model;
    std::map<std::string, std::vector<Entry>> graphs;
};

// Runs an encoder and returns its features, [features, size]: the output `name`, or the only one. The values in `inputs` have
// a row for each image, tile or audio, or for each patch when there is a grid. `cache` can be null. With one, the features of a
// thing can come from an earlier call; then those that are new run without it.
Tensor encode_features(const std::shared_ptr<Model> & model, const std::string & graph, const char * name, const std::vector<ValueMap> & inputs, DecoderCache * cache);

} // namespace transformers
