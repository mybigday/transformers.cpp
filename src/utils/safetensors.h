#pragma once

#include "transformers/backend.h"
#include "transformers/source.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Files of safetensors, so that other tools can look into what this library saves.
namespace transformers::safetensors {

const char * name_of(DType dtype); // throws when the format has no such type

struct Entry {
    std::string name;
    DType       dtype;
    Shape       shape;
};

// What the file begins with. The bytes of the tensors follow in the order of `entries`.
std::string header(const std::map<std::string, std::string> & metadata, const std::vector<Entry> & entries);

struct Place {
    std::string dtype; // as the format calls it
    Shape       shape;
    uint64_t    offset, size; // in the file
};

struct Contents {
    std::map<std::string, std::string> metadata;
    std::map<std::string, Place>       places;
};

// Throws when it is not such a file, or not all of it. That the size of a tensor is right for its shape is for read() to see.
Contents contents(const Blob & file);

// One of `file`, whose memory it uses when it can.
Tensor read(const BlobPtr & file, const std::string & name, const Place & place);

} // namespace transformers::safetensors
