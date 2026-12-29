# Runtimes

A backend runs the graphs of a model. The library does not link a runtime: it loads the one that you choose at run time, or takes the one that the page has on the [Web](web.md).

| | ONNX Runtime | LiteRT |
|---|---|---|
| Graphs | `.onnx` | `.tflite`, `.litertlm` |
| Version | 1.31 or later | 2.5 or later |
| Function | `make_ort_backend()` | `make_litert_backend()` |
| Leave it out of the build | `-DTFCPP_BACKEND_ORT=OFF` | `-DTFCPP_BACKEND_LITERT=OFF` |

The [table of tasks](../README.md#supported-tasks) says what was tested with which.

## ONNX Runtime

`make_ort_backend()` takes the path of the library, or an `OrtApiBase *` for a runtime that is linked statically. Without either, it looks for the library with the usual name.

`LoadOptions::session.providers` has the execution providers in order of preference; the CPU always comes last. A library that the application registered with ONNX Runtime comes before a provider of the same name that the runtime was built with. `LoadOptions::dtype` chooses the files, such as `"q4"`, and `LoadOptions::graph_dtypes` does so for single graphs.

A graph can have quantized inputs and outputs. Their scales come from the `QuantizeLinear` and `DequantizeLinear` nodes next to them, so the configs need not repeat them. For a model compiled for the Qualcomm NPU, set the directory and the provider:

```cpp
options.subfolder         = "qualcomm-snapdragon-8gen3/onnx";
options.session.providers = { { "QNN", { { "backend_path", "libQnnHtp.so" } } } };
options.session.context_dir = "/path/of/the/application/cache"; // for GTUF files
```

The provider opens what was compiled as a file of its own, so it cannot read it from a GTUF file. With `context_dir` the library writes it there when the model is loaded for the first time, and uses that file from then on. This takes disk space twice. The library never deletes these files, but the application can when no model is loaded. Without `context_dir` such a GTUF file works too, but it takes much more memory and time to load. A directory with the model needs neither.

Whisper small was tested on a QCS6490 with ONNX Runtime 1.31.1.

### Memory of a GPU or NPU

What one run makes for the next, such as key/value caches and the output of an encoder, stays in the memory of the provider. Only the logits are copied to the CPU in each step. Beam search and going back in a cache select on the device too; a cache is copied to the CPU when it is saved, and when it gets more room.

To go on with memory that the application has already, or with an output of the library:

```cpp
auto value    = session->wrap("pixel_values", { 1, 3, 224, 224 }, memory, owner); // no copy; `owner` lives as long as the value
void * output = value->device_memory();                                          // null on the CPU
```

For CUDA this is a pointer, and for WebGPU a `WGPUBuffer` of the device that ONNX Runtime uses.

QNN reads and writes usual CPU memory. If you set its provider option `enable_htp_shared_memory_allocator` to `"1"`, the library binds caches and outputs in memory that the CPU and the NPU share, so nothing is copied; it never sets the option itself. This was not tested on a device yet.

## Stopping a run

Every task has the option `stop` ([stop.h](../include/transformers/stop.h)). Another thread can end the run with it at any time, also while the model still reads a long prompt or an encoder runs:

```cpp
StopSource stop;
options.stop = stop.token();
auto answer  = generate->run(prompt, options); // another thread calls stop.request()
```

Tasks that make text return what they have until then, with `FinishReason::cancelled`. Others throw `Cancelled`. The pipeline can be used again, and a `DecoderCache` keeps what it had before the run, or the part of the run that is complete, unless the graph writes over it.

How soon a graph ends depends on the runtime. ONNX Runtime ends between two operators, which takes a few milliseconds on a computer. LiteRT does so too, but XNNPACK and accelerators often run a whole graph as one operator, which is then completed. The same can be true for other accelerators, such as an NPU. On the Web, only the next graph does not start.

## LiteRT

It runs `.tflite` graphs, and text generation with `.litertlm` files, such as those of [litert-community](https://huggingface.co/litert-community). The library is in the Python package `ai-edge-litert`, and for Android in `com.google.ai.edge.litert:litert`.

```cpp
#include <transformers/litert.h>

LoadOptions options;
options.session.cache_length = 2048;
auto generate = pipeline<TextGeneration>("gemma-4-E2B-it.litertlm", make_litert_backend("libLiteRt.so"), options);
```

### Repos with .tflite graphs

A repo can have `.tflite` graphs in place of `.onnx` ones, next to the same `config.json`, `tokenizer.json` and `preprocessor_config.json`, as a directory or packed into a `.gtuf` file: `pipeline<ImageClassification>("vit-tflite/", make_litert_backend("libLiteRt.so"))`.

- **Missing files**: most repos with `.tflite` graphs on the Hub have no `config.json`, and often no tokenizer either. Copy `config.json`, and `tokenizer.json` with `tokenizer_config.json` or `preprocessor_config.json`, from the model that the graph was made from (`base_model` in its README) into the same directory. They must fit the graph: some converters change the size of images, or put their normalization into the graph.
- **Graphs**: `model.tflite`, or with a dtype such as `model_fp16.tflite`; if there is only one, its name does not matter. The weights must be in the file.
- **Inputs and outputs** are found by their names, types and shapes, and by `architectures` in `config.json`, as converters often change the names. Images can have their channels last, and values can be quantized.
- **Fixed lengths**: shorter texts are padded, and longer ones give an error where a task does not cut them. Language models without a cache run the whole text for each token.
- **Not supported**: operators of TensorFlow ("select TF ops"), as LiteRT does not have them, and graphs with several signatures, except in `.litertlm` files.

### .litertlm files

- **`cache_length`** is how many tokens a chat can have (4096 by default). Newer files leave it open. On the CPU, the cache of models such as Qwen3 then begins with 512 tokens and grows up to this length. Where it cannot grow, as with Gemma 4 or on a GPU, all of it is used from the start, and a shorter one is faster. Older files have a fixed length, and the option changes nothing.
- **Tested models**: Qwen3 0.6B and Gemma 4 E2B. Of Gemma 4, only text works, not images and audio. Tokenizers in a file can be those of Hugging Face, or SentencePiece models of the type BPE.
- **GPU**: `options.session.providers = { { "GPU", {} } }`, with the accelerator next to the library. It was tested with OpenCL on one phone. The first load takes long, up to a minute for Gemma 4; to keep what it prepares for the next one, give the provider the options `serialization_dir`, `model_cache_key` (a name for the model), `serialize_program_cache` and `serialize_external_tensors` (`"true"`).
- **NPU**: `options.session.providers = { { "NPU", {} } }`, with a file made for that chip and the library of LiteRT for it (`libLiteRtDispatch_*.so`) next to `libLiteRt.so`. **It has not been run on an NPU yet.** The files have another structure, which was checked on the CPU with `gemma-4-E2B-it_NPU_Uncompiled.litertlm`: the logits are the same as those of the graphs in the order in which LiteRT-LM runs them. The TPU of a Pixel needs a Tensor G3 or later, and an app has to name `libedgetpu_litert.so` in a `<uses-native-library>` of its manifest.
- If nothing of a model can run on the chosen hardware, loading it fails, or for a file that is compiled for an NPU, the first run.
- One sequence at a time: no batches and no beam search.
- **Speed**: on the CPU it is close to LiteRT-LM, the runtime of Google for these files. On the GPU of a phone, LiteRT-LM is faster: 45 tokens per second instead of 26 with Qwen3 0.6B on a Pixel 7 Pro.

## Graphs without a pipeline

`transformers::transformers` alone runs graphs:

```cpp
#include <transformers/ort.h>
using namespace transformers;

auto source  = open_model("whisper-tiny.gtuf");  // or a repo directory
auto backend = make_ort_backend();                // or a library path, or an OrtApiBase *
auto session = backend->load(*source, "onnx/encoder_model.onnx");
auto outputs = session->run({ { "input_features", make_value(tensor) } });
```
