# Tests

`test_*.cpp` are run by `ctest --test-dir build`, `fixtures/` has their data, and `manual/` has programs to run by hand with real models, to compare with other libraries, and to measure. All are built into `build/tests/`.

- `test_gtuf`, `test_onnx_graph` and `test_litertlm` check files, and what is changed in graphs, without a runtime. `test_ort` runs graphs (skipped unless `TFCPP_ORT_LIBRARY` or the system has ONNX Runtime 1.31 or later).
- `build/tests/real_model <repo dir | file.gtuf> <graph.onnx> [copy]` loads a real model and prints an output hash, time and memory. `copy` loads it the usual way, for comparison.
- `test_tokenizer` compares with Hugging Face `tokenizers`, whose results `fixtures/tokenizers/golden.py` writes. To check other tokenizers: `python golden.py out.json <tokenizer.json>...`, then `test_tokenizer out.json`. The code has the layout of `tokenizers`: one directory for each stage and one file for each type. `chat.py` does the same for chat templates, with `test_tokenizer --chat out.json`.
  - Character classes and normalization come from tables of `tokenizers` (`tools/unicode_tables.py`). Regular expressions, lower case and `Digits` use newer tables than it does, so ids can differ for characters added after Unicode 16.
  - Where Python fails to add a list or null to a string, the chat template engine goes on. transformers.js writes nothing for null, or fails; this library writes `None`, like Python.
- `test_response_parser` compares the parser of answers with that of `transformers`: `fixtures/response/golden.py` runs the tests of `transformers` and records each parser. With `--fuzz` it writes random answers, for `test_response_parser out.json`.
- `test_processor` compares audio features with transformers.js, whose results `fixtures/processors/whisper.mjs` and `features.mjs` write.
- `test_speech_recognition` checks speech recognition with fake graphs: joining windows, times, each kind of model, and graphs with fixed shapes and quantized values.
- `transcribe <repo dir | file.gtuf> <16 kHz mono .wav>` runs a real model, and prints the output and the speed. `manual/speech_parity.mjs` compares it with transformers.js.
- `test_text_tasks`, `test_image_tasks`, `test_multimodal_tasks` and `test_audio_tasks` check the other tasks with fake graphs. The numbers for resizing images are those of Pillow, and most others those of `transformers`.
- `test_phonemizer` checks pinyin with the dictionary of cpp-pinyin, and Phonemis with a small lexicon of its own.
- `run_pipeline <task> <repo dir> <dtype> cases.json` runs any task with a real model and prints the outputs as JSON. It reads images as binary PPM and audio as 16-bit WAV.
- `manual/hf_parity.py` compares it with `transformers`; the comment in it says how to run it.
- `test_math` compares numeric code with slow and simple versions, with each instruction set that the CPU has. `bench_processor` measures it.
- `test_generation` compares the choice of tokens with `transformers`, whose results `fixtures/generation/golden.py` writes, and checks that random tokens come as often as they should. `bench_generation` measures it, and `fixtures/generation/bench_generation.py` does so for `transformers`.
- `test_decoder` checks every kind of key/value cache with small models that must all give the same logits (`fixtures/generation/decoders.py`; it needs `onnx` 1.19 or later): with a cache, each step must be the same as running the whole text again. `test_decoder --provider WebGPU [cache...]` does the same in the memory of an accelerator, with a library that has the provider, such as that of `onnxruntime-node`. `test_decoder <repo dir> [dtype] [provider]` checks a real model.
- `test_grammar` writes random text under each format and checks that it is valid. `test_grammar <repo dir>` does so with the tokenizer of a real model.
- `test_litert` is skipped unless `TFCPP_LITERT_LIBRARY` or the system has LiteRT 2.5 or later, such as `ai_edge_litert/libLiteRt.so` of the Python package `ai-edge-litert`. `fixtures/litert/generate.py` writes its models, and `fixtures/tflite/generate.py` the repos with `.tflite` graphs, which the tests in Chrome use too.
- `test_tflite` checks how the inputs and outputs of `.tflite` graphs become those that the tasks know, with fake graphs.
- `generate` runs a real model, and prints the text and the speed. It uses LiteRT when `TFCPP_LITERT_LIBRARY` is set.
- `pipeline_parity` compares real models with transformers.js; see `manual/pipeline_parity.mjs`.
- `test_ort` also checks that the graphs which the library changes to run faster give the same results, and that those of `optimize()` are close.
- `manual/benchmark.py` makes the tables of [docs/benchmarks.md](../docs/benchmarks.md), with `generate`, `transcribe` and the `bench_*` programs, `manual/benchmark.mjs` for transformers.js, and `manual/benchmark_parts.py` for Python libraries.
- `manual/serve_openai.py` uses a running [`tfcpp serve`](../docs/serve.md) through the Python SDK of OpenAI.
- `fixtures/generate.py` writes the small models.

On an Android device: configure with `-DTFCPP_TEST_FIXTURES=<dir on the device>/fixtures`, push the tests, the fixtures and `libonnxruntime.so`, and set `TMPDIR` and `TFCPP_ORT_LIBRARY` there.

In Chrome:

```sh
mkdir -p dist/fx dist/web && cp tests/fixtures/*.onnx* dist/fx/ && echo '{"model_type":"fixture"}' > dist/fx/config.json
build/tfcpp pack dist/fx dist/web/fixtures.gtuf
build/tfcpp pack tests/fixtures/tflite/text dist/web/text.gtuf
GTUF_DIR=dist/web node tests/web/run.mjs <onnxruntime-web/dist> build-web-jspi build-web-asyncify
```

WebGPU is tested with a GPU that Chrome emulates, and WebNN on the CPU. `node tests/web/node.mjs <onnxruntime-node dir> <build dir>...` runs these tests in Node.js, which needs a GPU, or Vulkan on the CPU (lavapipe).

The tests in Chrome also test LiteRT.js if `@litertjs/core` is in the same `node_modules` as `onnxruntime-web`. Add `--model file.gtuf graph.onnx` to test a real model instead. Its outputs are compared with those of `onnxruntime-web` alone if a copy of the graph file is next to the `.gtuf`.
