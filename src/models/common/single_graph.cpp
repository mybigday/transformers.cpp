#include "models/common/single_graph.h"

#include "transformers/error.h"

namespace transformers {

SingleGraph::SingleGraph(ModelContext & context, const char * file) : graphs_(context.model({ { "model", file } })) {}

ValueMap SingleGraph::run_images(const ValueMap & values) const {
    ValueMap feeds = values;
    for (const auto & input : inputs()) {
        const bool pixels = input.name == "pixel_values" || inputs().size() == 1;
        if (pixels) {
            const auto value = values.at("pixel_values");
            if (input.dtype == DType::f32 && !input.quantization) {
                feeds[input.name] = value;
            } else {
                const Tensor numbers = value->to_cpu();
                feeds[input.name]    = make_value(from_float(input, numbers.shape(), numbers.as<float>()));
            }
        } else if (input.name == "pixel_mask") {
            // Each image is run alone, so there is no padding. Some graphs want a mask of another size than the image.
            Shape shape = values.at("pixel_values")->shape();
            shape.erase(shape.begin() + 1);
            for (size_t i = 0; i < shape.size() && i < input.shape.size(); ++i) {
                if (input.shape[i] > 0) shape[i] = input.shape[i];
            }
            feeds[input.name] = make_value(to_integers(input.dtype, shape, std::vector<int64_t>(element_count(shape), 1)));
        }
    }
    return run(feeds);
}

Tensor SingleGraph::find(const ValueMap & outputs, std::initializer_list<const char *> names) {
    for (const char * name : names) {
        if (const auto it = outputs.find(name); it != outputs.end()) return to_float(*it->second);
    }
    return {};
}

Tensor SingleGraph::get(const ValueMap & outputs, std::initializer_list<const char *> names) {
    Tensor out = find(outputs, names);
    if (out.dtype() == DType::undefined) throw Error(std::string("the model has no output '") + *names.begin() + "'");
    return out;
}

} // namespace transformers
