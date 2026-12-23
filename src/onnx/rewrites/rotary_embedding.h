#pragma once

#include "onnx/graph_values.h"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>

// Finds rotary embeddings that a graph computes step by step: x * cos + rotate_half(x) * sin.
namespace transformers::onnx {

// Appends a range of the external file `location` to `out`; without `length`, up to the end.
using ReadData = std::function<void(const std::string & location, uint64_t offset, std::optional<uint64_t> length, std::string & out)>;

// The operator RotaryEmbedding of ONNX Runtime does the same with the first halves of the rows of `cos` and `sin`, whatever
// the positions are that they are for: those halves are the same as the second ones.
struct Rotation {
    std::string x;            // [batch, heads, length, size]
    std::string cos, sin;     // their last two dimensions are [length, rotated], and the others are 1, or the batch
    std::string made;         // how the graph computes them: the same for the same values
    std::string rows;         // when it is not empty, those are only the rows with these numbers in the tables `cos` and `sin`
    int64_t     rotated = 0;  // how much of `size` it turns, from the start
    bool        part    = false; // not all of it
};

class RotationMatcher {
public:
    RotationMatcher(const Scope & scope, const ReadData & read) : scope_(scope), read_(read) {}

    // Nothing when a value is not a rotary embedding, or when it cannot be proven that the operator does the same.
    std::optional<Rotation> match(const std::string & name);

private:
    struct Range { // of the last dimension of a tensor
        std::string tensor;
        int64_t     begin = 0, end = 0, size = 0;
    };

    std::optional<Range> range(const std::string & name) const;

    // How a tensor with two equal halves in the last dimension is made
    struct Mirrored {
        std::string how;
        std::string alike; // the same for cosines and sines of the same angles
    };

    // Nothing when it is not certain that the halves are equal.
    std::optional<Mirrored> mirrored(const std::string & name, int depth = 0);
    std::optional<Mirrored> mirrored_sections(const Operator & concat, int depth);

    struct Table {
        bool    equal_halves = false;
        int64_t rows = 0, type = 0;
    };

    const Table & table(const std::string & name);
    bool        same_for_heads(const std::string & name) const;
    std::string without_unsqueeze(std::string name) const;

    // The whole table that Gather takes rows from, although many exports cut it to the length of the cache before
    std::string uncut(const std::string & rows);

    const Scope &                scope_;
    const ReadData &             read_;
    std::map<std::string, Table> tables_;
};

} // namespace transformers::onnx
