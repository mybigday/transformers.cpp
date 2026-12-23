#pragma once

#include "nlohmann/json.hpp"
#include "transformers/backend.h"

#include <memory>
#include <string>

namespace transformers {

// A .tflite graph of a model of transformers, with the inputs and outputs that the ONNX graph of that model has. Converters lose
// names, and most graphs have a fixed shape. This gives inputs and outputs their usual names, pads texts to the length of the
// graph, runs the rows of a batch one after another when the graph takes one, turns images that have the channels last, and takes
// whole numbers of any type. A decoder without a cache gets one that holds the tokens, so that it can be used as others are.
//
// `stem` is the name of the file as for ONNX, such as "encoder_model". Names that are not certain stay as they are. Graphs that
// are made for text generation, with a cache or several signatures, are returned unchanged.
std::shared_ptr<Session> adapt_tflite_graph(std::shared_ptr<Session> graph, const nlohmann::json & config, const std::string & stem);

// The most tokens that a text can have for a graph of adapt_tflite_graph(); 0: any
size_t text_length_of(const Session & graph);

} // namespace transformers
