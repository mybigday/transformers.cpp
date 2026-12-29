# Building

Needs CMake 3.18 and a compiler for C++17, or C++20 for Phonemis.

```sh
cmake -B build && cmake --build build
```

CMake downloads PCRE2 and utf8proc for the tokenizer, and [XGrammar](https://github.com/mlc-ai/xgrammar) for structured output. The runtimes are not part of the build: see [Runtimes](runtimes.md).

## In a CMake project

```cmake
add_subdirectory(transformers.cpp)
target_link_libraries(app PRIVATE transformers::pipelines)
```

| Target | What it has |
|---|---|
| `transformers::transformers` | model files, backends and graphs |
| `transformers::pipelines` | also tokenizers, processors and all tasks |
| `transformers::grammar` | [structured output](text-generation.md#structured-output) |
| `transformers::phonemizers` | [phonemes and pinyin](speech.md#text-to-speech-and-music) for speech models |

## Options

| Option | Default | |
|---|---|---|
| `TFCPP_PIPELINES` | on | the tokenizer and the pipelines |
| `TFCPP_GRAMMAR` | on | structured output, with XGrammar |
| `TFCPP_PHONEMIS`, `TFCPP_PINYIN` | on | the phonemizers; the first needs C++20 |
| `TFCPP_SERVER` | on with the tools, not on the Web | [`tfcpp serve`](serve.md), with cpp-httplib, stb_image and dr_libs |
| `TFCPP_BACKEND_ORT`, `TFCPP_BACKEND_LITERT` | on | the backends |
| `TFCPP_WEB_ASYNC` | | for the Web: `jspi` or `asyncify` |

## For the Web

Build both variants. `transformers.mjs` picks the one that works in the browser:

```sh
emcmake cmake -B build-web-jspi -DTFCPP_WEB_ASYNC=jspi && cmake --build build-web-jspi
emcmake cmake -B build-web-asyncify -DTFCPP_WEB_ASYNC=asyncify && cmake --build build-web-asyncify
```

Serve [transformers.mjs](../bindings/web/transformers.mjs) in the same directory as the `tfcpp.*.mjs` and `tfcpp.*.wasm` files of both builds.

## Platforms

Linux, macOS, Windows, Android, iOS, tvOS and the Web, on x64 and arm64, and on 32-bit ARM for Android.

The library only hands the graphs to the runtime. Which GPUs and NPUs work is up to that: see the [execution providers of ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) and the [accelerators of LiteRT](https://ai.google.dev/edge/litert).
