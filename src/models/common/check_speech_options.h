#pragma once

#include "transformers/error.h"
#include "transformers/tasks.h"

#include <string>

namespace transformers {

// Throws for a language or a translation, when a model has no such options.
inline void check_only_transcribes(const AutomaticSpeechRecognition::Options & options, const std::string & model, bool languages = false) {
    if (!languages && !options.language.empty()) throw Error("the model (" + model + ") has no choice of languages");
    if (!options.task.empty() && options.task != "transcribe") throw Error("the model (" + model + ") can only transcribe");
}

// Throws for what only a search among several texts can do, when a model has none.
inline void check_no_search(const AutomaticSpeechRecognition::Options & options, const std::string & model) {
    if (options.num_beams.value_or(1) > 1) throw Error("the model (" + model + ") has no beam search, so num_beams must be 1");
    if (!options.hotwords.empty()) throw Error("the model (" + model + ") does not support hotwords");
}

} // namespace transformers
