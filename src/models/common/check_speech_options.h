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

} // namespace transformers
