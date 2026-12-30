# Development

## Where things are

| Directory | What is in it |
|---|---|
| `src/pipeline` | one file for each task: it connects a kind of model with processors and tokenizers |
| `src/models` | the models, each behind an interface of `models.h`. A file has the name of a `model_type`, or of a kind of model when many types share it |
| `src/models/generation`, `src/models/common` | the decoder loop with its caches and sampling; what several models share |
| `src/processor` | what `preprocessor_config.json` and `processor_config.json` name |
| `src/tokenizer` | what `tokenizer.json` names, with the directories of Hugging Face `tokenizers`; chat templates, and the parser of answers |
| `src/math` | numeric code, with SIMD kernels |
| `src/source` | where the files of a model come from: a directory, GTUF, `.litertlm` |
| `src/onnx` | what is read from ONNX graphs without a runtime, and `optimize()` |
| `src/onnx/rewrites` | one file for each change to an ONNX graph |
| `src/tflite` | the same for LiteRT models |
| `src/backend` | the runtimes |
| `src/utils` | helpers for strings, characters, configs, tensors and file encodings that several parts need |

The public headers are in `include/transformers`, and [tests/README.md](../tests/README.md) says what each test does.

## Adding a built-in type

A file for a pipeline, model, processor or part of a tokenizer registers what it implements, and the build finds it. There is no list to edit:

```cpp
#include "tokenizer/registry.h"

namespace transformers::tokenizer {

TFCPP_REGISTER(reverse) {
    registry.add_decoder("Reverse", [](const json &) -> Decoder {
        return [](Tokens tokens) { return Tokens(tokens.rbegin(), tokens.rend()); };
    });
}

} // namespace transformers::tokenizer
```

An application does the same from the outside with a [Registry](../include/transformers/registry.h).

## Tests

```sh
TFCPP_ORT_LIBRARY=/path/to/libonnxruntime.so ctest --test-dir build   # .dylib, .dll
```

Only the tests read `TFCPP_ORT_LIBRARY` and `TFCPP_LITERT_LIBRARY`. Those that need a runtime are skipped without it.

## Documentation

The API reference is made of the comments in the public headers and in `transformers.d.mts`, so it is never written by hand:

```sh
cmake -S docs -B build-docs && cmake --build build-docs   # build-docs/html/index.html
```

This needs Doxygen 1.12 or later, and Node.js. The workflow `docs.yml` builds it with all warnings as errors. From `main` it publishes the website on [GitHub Pages](https://mybigday.github.io/transformers.cpp/); for other branches the website is an artifact of the run. Changes of the documentation alone do not run the tests in `ci.yml`.

- `///` before a declaration, or `///<` after a member, is documentation. Its first sentence is the summary in lists. `//` is for those who read the code.
- Code goes between fences, and names with `<` or `@` in them between backticks.
- A guide says how to use a task, not what is special about each model. A new model is at most a name in a table there; what its graphs must look like is a comment in its file in `src/models`, and how to use a repo is in the model card.
- The guides are the files in `docs`. A new one also needs a line in `docs/site/menu.xml`, for the menu.
- The tables of [benchmarks](benchmarks.md) are the output of `tests/manual/benchmark.py`. Measure all of a table again rather than one row, and put what an option does into [Performance](performance.md).
