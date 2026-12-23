#include "source/graph_formats.h"
#include "transformers/registry.h"

#include "transformers/error.h"
#include "transformers/model.h"
#include "utils/string.h"

namespace transformers {

void register_builtin(Registry & registry); // generated: calls each TFCPP_REGISTER

Registry Registry::builtin() {
    Registry registry;
    register_builtin(registry);
    return registry;
}

void Registry::no_match(const char * what, const ModelContext & context, const std::vector<std::string> & names) {
    check_formats(context.source(), context.backend());
    std::string message = std::string("no implementation of ") + what + " for this model (model_type '" + context.model_type() + "')";
    for (size_t i = 0; i < names.size(); ++i) message += (i ? ", " : "; tried: ") + names[i];
    // Repos of converted graphs often have nothing else.
    const auto has = [&](const char * file) { return context.source().contains(file); };
    std::string missing;
    if (!has("config.json")) missing = "config.json";
    if (!has("tokenizer.json") && !has("preprocessor_config.json")) missing += std::string(missing.empty() ? "" : ", ") + "tokenizer.json or preprocessor_config.json";
    if (!missing.empty()) message += "; the model has no " + missing + ": copy the JSON files of the model that it was made from";
    // The graphs can be in another directory than the usual one.
    const std::string & folder = context.options().subfolder;
    std::string         others;
    bool                there = false;
    for (const auto & file : context.source().list()) {
        if (!ends_with(file.name, context.backend().graph_extension())) continue;
        const size_t      slash = file.name.rfind('/');
        const std::string in    = slash == std::string::npos ? "" : file.name.substr(0, slash);
        there |= in == folder;
        if (others.find("'" + in + "'") == std::string::npos) add_to_list(others, "'" + in + "'");
    }
    if (!there && !others.empty()) message += "; its graphs are not in '" + folder + "': set LoadOptions::subfolder to " + others;
    throw Error(message);
}

std::shared_ptr<ModelContext> make_context(ModelSourcePtr source, std::shared_ptr<Backend> backend, const LoadOptions & options,
                                           std::shared_ptr<const Registry> registry) {
    return std::make_shared<ModelContext>(std::move(source), std::move(backend), options, std::move(registry));
}

} // namespace transformers
