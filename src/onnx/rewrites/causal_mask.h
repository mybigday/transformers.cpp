#pragma once

#include "onnx/graph_values.h"

#include <map>
#include <optional>
#include <set>
#include <string>

namespace transformers::onnx {

// Finds masks that hide all later tokens. GroupQueryAttention can then be told so, and ONNX Runtime has faster code for that.
class CausalMask {
public:
    // `past`: the keys of earlier tokens, [batch, heads, length, size], an input of the graph
    CausalMask(const Scope & scope, const std::string & past) : scope_(scope), past_(past) {}

    // Whether `mask`, which is added to the scores, is very low in each row i for all columns after length of `past` + i.
    // The mask has a column for each token. False when that cannot be proven, so also for ways to write a mask that are not known here.
    bool hides_later(const std::string & mask) { return fact(mask).kind == Kind::low; }

private:
    // What is known about the last two dimensions, rows and columns; a value with fewer of them is repeated, as ONNX does.
    enum class Kind {
        nothing,
        row,    // the number of the row, or of the column, plus the length of the past if `after_past`
        column,
        later,  // true, or 1, where the column is after the token of the row
        low,    // very low there
    };
    struct Fact {
        Kind kind       = Kind::nothing;
        bool after_past = false;
        int  rank       = -1; // -1: not known
    };

    Fact fact(const std::string & name, int depth = 0);
    Fact find(const std::string & name, int depth);
    bool scatters_in_place(const Operator & scatter, int depth);
    bool is_past(const std::string & name) const;
    std::optional<Numbers> numbers(const std::string & name) const;
    bool is_number(const std::string & name, double value) const;
    bool same_shape(const std::string & a, const std::string & b) const;
    void shape_of(const std::string & name, std::set<std::string> & out, int depth = 0) const;

    const Scope &               scope_;
    std::string                 past_;
    std::map<std::string, Fact> facts_;
};

} // namespace transformers::onnx
