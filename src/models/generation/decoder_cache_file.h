#pragma once

#include "transformers/backend.h"
#include "transformers/generation.h"
#include "transformers/source.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

// A DecoderCache in a file. The format is safetensors, so that other tools can look into it.
namespace transformers {

// One tensor of a cache that is to be written. `read` gives it when it is its turn, so that there is only one copy at a time.
struct CachePart {
    std::string             name;
    DType                   dtype;
    Shape                   shape;
    std::function<Tensor()> read;
};

// What is in the file. The tensors stay there until they are wanted.
struct DecoderCache::Saved {
    std::string          model; // Model::identity()
    std::vector<int64_t> ids;
    std::vector<size_t>  checkpoints; // the lengths
    BlobPtr              file;

    // Throws when there is no such tensor, or when it is another one than the graph takes. Its memory is that of the file.
    Tensor tensor(const std::string & name, DType dtype, const Shape & shape) const;

    struct Place {
        std::string dtype;
        Shape       shape;
        uint64_t    offset, size;
    };
    std::map<std::string, Place> places;
};

// `checkpoints` and `ids` as in Saved.
void write_decoder_cache(const std::filesystem::path & path, const std::string & model, const std::vector<int64_t> & ids, const std::vector<size_t> & checkpoints, std::vector<CachePart> parts);

} // namespace transformers
