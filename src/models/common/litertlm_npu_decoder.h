#pragma once

#include "transformers/backend.h"

#include <memory>

namespace transformers {

// The decoder of a LiteRT-LM file for NPUs, as one with a usual cache. An NPU runs only the layers there: `graph` takes the masks and
// the numbers that stand for positions, which `aux` makes on the CPU, and returns only what the cache gets, which is written to it
// here. It has signatures for some lengths of the cache, such as "decode_cache_640", of which the result has one: "decode".
std::shared_ptr<Session> make_npu_decoder(std::shared_ptr<Session> graph, std::shared_ptr<Session> aux);

} // namespace transformers
