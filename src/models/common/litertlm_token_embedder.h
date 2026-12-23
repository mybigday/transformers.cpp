#pragma once

#include "transformers/model.h"

#include <map>
#include <memory>
#include <string>

namespace transformers {

// Graphs of LiteRT-LM that give the embedding of one token each time, as one graph for any number of them: it takes input_ids
// [1, tokens] and returns embeddings [1, tokens, ...] with the names in `graphs`. Those are the names of the graphs in `model`.
std::shared_ptr<Session> make_token_embedder(std::shared_ptr<Model> model, const std::map<std::string, std::string> & graphs);

} // namespace transformers
