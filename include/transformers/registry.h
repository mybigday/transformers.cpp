#pragma once

#include "transformers/pipeline.h"
#include "transformers/processor.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace transformers {

class ModelContext; // model.h

/// What an implementation of T makes: a pipeline when T is a task (tasks.h), and T itself when it is a kind of model
/// (models.h).
template <class T, class = void> struct Implemented {
    using type = T;
};
template <class T> struct Implemented<T, std::void_t<typename T::Input>> {
    using type = Pipeline<T>;
};

/// One way to do a task, or to run a kind of model, for the repos that it matches.
template <class T> struct Implementation {
    std::string name; ///< for messages, e.g. "whisper"

    /// Looks at the config and the files. Must not load anything large.
    std::function<bool(const ModelContext &)> matches;

    /// Makes the components that it needs, and throws when one is missing.
    std::function<std::unique_ptr<typename Implemented<T>::type>(ModelContext &)> create;
};

/// Which implementations there are: of tasks, of the kinds of models that these need, and of the classes that
/// processor configs name. The one that was added last is asked first, so an application can replace a built-in one:
///
/// ```cpp
/// Registry registry = Registry::builtin();
/// registry.add<SequenceClassificationModel>({ "mine", matches, create }); // a model, for the pipeline that exists
/// registry.add<TextClassification>({ "mine", matches, create });          // or all of the task
/// ```
class Registry {
public:
    static Registry builtin();

    template <class T> void add(Implementation<T> implementation) {
        entries_[typeid(T).name()].push_back(std::make_shared<Implementation<T>>(std::move(implementation)));
    }

    /// The names of all implementations that match a model, the one that is used first. Built-in ones must
    /// not overlap: the order in which they are added is not defined.
    template <class T> std::vector<std::string> matching(const ModelContext & context) const {
        std::vector<std::string> names;
        if (const auto it = entries_.find(typeid(T).name()); it != entries_.end()) {
            for (auto entry = it->second.rbegin(); entry != it->second.rend(); ++entry) {
                const auto & implementation = *static_cast<const Implementation<T> *>(entry->get());
                if (implementation.matches(context)) names.push_back(implementation.name);
            }
        }
        return names;
    }

    template <class T> std::unique_ptr<typename Implemented<T>::type> create(ModelContext & context) const {
        std::vector<std::string> names;
        if (const auto it = entries_.find(typeid(T).name()); it != entries_.end()) {
            for (auto entry = it->second.rbegin(); entry != it->second.rend(); ++entry) {
                const auto & implementation = *static_cast<const Implementation<T> *>(entry->get());
                if (implementation.matches(context)) return implementation.create(context);
                names.push_back(implementation.name);
            }
        }
        no_match(T::name, context, names);
    }

    /// `type` is a feature_extractor_type, an image_processor_type, or a processor_class. The config is
    /// the part of the file that is about the component.
    template <class T> using Factory = std::function<std::shared_ptr<const T>(const nlohmann::json & config)>;
    using ProcessorFactory           = std::function<std::shared_ptr<const Processor>(const nlohmann::json & config, Processor::Components components)>;

    void add_feature_extractor(const std::string & type, Factory<FeatureExtractor> factory) { feature_extractors_[type] = std::move(factory); }
    void add_image_processor(const std::string & type, Factory<ImageProcessor> factory) { image_processors_[type] = std::move(factory); }
    void add_processor(const std::string & type, ProcessorFactory factory) { processors_[type] = std::move(factory); }

    /// From the contents of preprocessor_config.json and processor_config.json; either may be empty. `model_type` is
    /// for old ones, which do not say what they are for.
    std::shared_ptr<const Processor> create_processor(const nlohmann::json & preprocessor_config, const nlohmann::json & processor_config,
                                                      std::shared_ptr<const Tokenizer> tokenizer, const std::string & model_type = {}) const;

private:
    [[noreturn]] static void no_match(const char * what, const ModelContext & context, const std::vector<std::string> & names);

    // By the name of the type: for Apple, one type is two when a program hides its symbols and this library does not.
    std::map<std::string, std::vector<std::shared_ptr<void>>> entries_;
    std::map<std::string, Factory<FeatureExtractor>>          feature_extractors_;
    std::map<std::string, Factory<ImageProcessor>>            image_processors_;
    std::map<std::string, ProcessorFactory>                   processors_;
};

/// The processor of a model, without a pipeline or a backend. Loads the tokenizer, if the model has
/// one, unless it is given.
std::shared_ptr<const Processor> load_processor(const ModelSource & source, const Registry & registry = Registry::builtin(),
                                                std::shared_ptr<const Tokenizer> tokenizer = nullptr);

std::shared_ptr<ModelContext> make_context(ModelSourcePtr source, std::shared_ptr<Backend> backend, const LoadOptions & options,
                                           std::shared_ptr<const Registry> registry);

template <class Task>
std::unique_ptr<Pipeline<Task>> pipeline(ModelSourcePtr model, std::shared_ptr<Backend> backend, const LoadOptions & options, const Registry * registry) {
    const auto classes = std::make_shared<const Registry>(registry ? *registry : Registry::builtin());
    return classes->create<Task>(*make_context(std::move(model), std::move(backend), options, classes));
}

} // namespace transformers
