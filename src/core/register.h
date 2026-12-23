#pragma once

// Adds what a file implements to the built-in types:
//
//   TFCPP_REGISTER(whisper) {
//       registry.add_feature_extractor("WhisperFeatureExtractor", ...);
//   }
//
// The build finds it by itself, so there is no list to add the file to. It must start a line, outside
// of any #if, in the namespace of the Registry that it adds to, and the name must be unique there.
#define TFCPP_REGISTER(name)                  \
    void register_##name(Registry & registry); \
    void register_##name(Registry & registry)
