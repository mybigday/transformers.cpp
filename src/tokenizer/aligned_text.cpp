#include "tokenizer/aligned_text.h"

namespace transformers::tokenizer {

void Rewriter::add(const std::vector<Change> & changes, size_t at) {
    const std::string_view old = source();
    size_t                 previous = at;
    if (at == 0) {
        previous = kFront;
    } else {
        do --previous;
        while (previous > 0 && unicode::is_continuation(old[previous]));
    }
    for (const Change & change : changes) {
        if (change.extra > 0 || at >= old.size()) {
            add(change.c, previous);
            continue;
        }
        add(change.c, at);
        for (int i = change.extra; i <= 0 && at < old.size(); ++i) {
            previous = at;
            at += unicode::length(old[at]);
        }
    }
}

} // namespace transformers::tokenizer
