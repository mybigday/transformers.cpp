#pragma once

#include "nlohmann/json.hpp"
#include "transformers/pipeline.h"
#include "transformers/processor.h"

#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

/// @file
/// The parts that implementations of models and tasks are made of.
namespace transformers {

/// A JSON file of the repo; an empty object when absent.
nlohmann::json read_json(const ModelSource & source, const std::string & file);

/// The graphs of a model by name, e.g. { "encoder", "decoder" }.
class Model {
public:
    explicit Model(std::map<std::string, std::shared_ptr<Session>> sessions, std::string identity = {}) : sessions_(std::move(sessions)), identity_(std::move(identity)) {}

    /// The same for the same files of graphs and weights only. It is made of their sizes and of samples of them.
    const std::string & identity() const { return identity_; }

    Session & session(const std::string & name) const;
    bool      has(const std::string & name) const { return sessions_.count(name) > 0; }

    /// Runs a graph with the values that it has inputs for; the others are ignored, so one set of
    /// values serves models that differ in optional inputs. Throws when an input is missing. Values
    /// stay on the device, so outputs can be fed back.
    ValueMap run(const std::string & name, const ValueMap & values, const std::vector<std::string> & wanted = {}) const;

private:
    std::map<std::string, std::shared_ptr<Session>> sessions_;
    std::string                                     identity_;
};

/// A model that is being loaded. Makes the default components from the usual files; an
/// implementation that needs others makes them itself from `source()`.
class ModelContext {
public:
    ModelContext(ModelSourcePtr source, std::shared_ptr<Backend> backend, LoadOptions options, std::shared_ptr<const Registry> registry);

    const ModelSource &    source() const { return *source_; }
    Backend &              backend() const { return *backend_; }
    const LoadOptions &    options() const { return options_; }
    const nlohmann::json & config() const { return config_; } ///< config.json; an empty object when absent

    std::string model_type() const;
    bool        has_type(std::initializer_list<const char *> types) const; ///< whether model_type is one of these
    /// Whether config.json names an architecture that ends so, e.g. "ForSequenceClassification".
    bool has_architecture(const std::string & suffix) const;

    /// A JSON file of the repo; an empty object when absent.
    nlohmann::json json(const std::string & file) const { return read_json(*source_, file); }

    /// From tokenizer.json and tokenizer_config.json; the same object every time.
    std::shared_ptr<const Tokenizer> tokenizer();

    /// From preprocessor_config.json and processor_config.json, with the classes that they name; the
    /// same object every time. Throws when the model has no processor.
    std::shared_ptr<const Processor> processor();

    /// Whether there is a graph with this file name, in any dtype.
    bool has_graph(const std::string & stem) const;

    /// Loads graphs by file name without dtype suffix: { "decoder", "decoder_model_merged" }. A graph
    /// that is loaded already is shared.
    std::shared_ptr<Model> model(const std::map<std::string, std::string> & graphs) { return model(graphs, options_.session); }
    std::shared_ptr<Model> model(const std::map<std::string, std::string> & graphs, const SessionOptions & session);

    /// One of LoadOptions::parts, with the dtype of `name` in graph_dtypes, or else that of this model when it has that.
    ModelContext part(const std::string & name) const;

    /// The graph of another model, by the name "model": that of part(name) when it was given, which is its "model" or "decoder_model", or else the graph `stem` of
    /// this model, in any dtype when it does not have the general one. Codecs that make sound of codes are ("codec", "codec_decode").
    std::shared_ptr<Model> part_or_graph(const std::string & name, const std::string & stem);

    /// The implementation of a kind of model (models.h) for this one, and whether there is one.
    template <class Kind> bool                  supports() const { return !registry_->matching<Kind>(*this).empty(); }
    template <class Kind> std::unique_ptr<Kind> load() { return registry_->create<Kind>(*this); }

private:
    std::string dtype_of(const std::string & stem) const;
    std::string find_graph(const std::string & stem) const;
    bool        has_dtype(const std::string & stem, const std::string & dtype) const;
    std::map<std::string, std::string> other_names(const std::string & stem) const; ///< files of a graph by dtype, for .tflite

    ModelSourcePtr                                  source_;
    std::shared_ptr<Backend>                        backend_;
    LoadOptions                                     options_;
    nlohmann::json                                  config_;
    std::shared_ptr<const Registry>                 registry_;
    std::shared_ptr<const Tokenizer>                tokenizer_;
    std::shared_ptr<const Processor>                processor_;
    std::map<std::string, std::shared_ptr<Session>> sessions_;
};

/// float32 values of a float32, float16 or float64 tensor, or of whole numbers that stand for real ones.
Tensor to_float(const Value & value, const std::optional<Quantization> & quantization = std::nullopt);
void   to_float(DType dtype, const void * from, size_t count, const std::optional<Quantization> & quantization, float * out);

/// Real numbers as `input` wants them.
Tensor from_float(const ValueInfo & input, Shape shape, const float * values);

/// Whole numbers as the type that a graph wants: integers, booleans or float32.
Tensor to_integers(DType dtype, Shape shape, const std::vector<int64_t> & values);

} // namespace transformers
