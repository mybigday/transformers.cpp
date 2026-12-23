#pragma once

#include "transformers/models.h"

#include <initializer_list>

namespace transformers {

// A model that is one graph, which is run once.
class SingleGraph {
public:
    explicit SingleGraph(ModelContext & context, const char * file = "model");

    // Values that the graph has no input for are ignored.
    ValueMap run(const ValueMap & values) const { return graphs_->run("model", values); }

    // For images: numbers become what the graph takes, and a graph with one input gets the pixels whatever its name is.
    ValueMap run_images(const ValueMap & values) const;

    // The first of these outputs that there is, and an empty tensor or an error when there is none
    static Tensor find(const ValueMap & outputs, std::initializer_list<const char *> names);
    static Tensor get(const ValueMap & outputs, std::initializer_list<const char *> names);

    Tensor run(const ValueMap & values, std::initializer_list<const char *> names) const { return get(run(values), names); }
    Tensor run_images(const ValueMap & values, std::initializer_list<const char *> names) const { return get(run_images(values), names); }

    const std::vector<ValueInfo> & inputs() const { return graphs_->session("model").inputs(); }
    const std::vector<ValueInfo> & outputs() const { return graphs_->session("model").outputs(); }

private:
    std::shared_ptr<Model> graphs_;
};

} // namespace transformers
