# transformers.cpp

[![CI](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Run [transformers.js](https://github.com/huggingface/transformers.js) models natively and on the Web, from C++17 or JavaScript.

- **One interface for each task**, whatever the model is, with the task names and options of Hugging Face `transformers`.
- **Your choice of runtime**: ONNX Runtime or LiteRT, on a desktop, a phone or a web page. It is loaded at run time and not part of the build.
- **Models as they are**: a repo directory, the same repo in one [`.gtuf` file](docs/gtuf.md), or a `.litertlm` file. Weights are mapped in place, not extracted.
- **Fast and small in memory**: see the [benchmarks](docs/benchmarks.md) next to transformers.js, llama.cpp and whisper.cpp.

The project is young, and its API can still change.

| Package | For | |
|---|---|---|
| [@fugood/transformers.node](https://www.npmjs.com/package/@fugood/transformers.node) | Node.js and Electron | [![npm](https://img.shields.io/npm/v/@fugood/transformers.node.svg)](https://www.npmjs.com/package/@fugood/transformers.node) |
| [transformers.rn](https://www.npmjs.com/package/transformers.rn) | React Native | [![npm](https://img.shields.io/npm/v/transformers.rn.svg)](https://www.npmjs.com/package/transformers.rn) |
| [transformers.wasm](https://www.npmjs.com/package/transformers.wasm) | the Web | [![npm](https://img.shields.io/npm/v/transformers.wasm.svg)](https://www.npmjs.com/package/transformers.wasm) |

## Quick start

```cmake
add_subdirectory(transformers.cpp)
target_link_libraries(app PRIVATE transformers::pipelines)
```

```cpp
#include <transformers/ort.h>
#include <transformers/pipeline.h>
using namespace transformers;

// A directory with the files of a repo, and the ONNX Runtime library of the system, or of a path that you give
auto classify = pipeline<TextClassification>("distilbert-sst2/", make_ort_backend());
for (const Label & l : classify->run("I love this movie!")) std::cout << l.label << " " << l.score << "\n";
```

On the Web:

```js
import * as ort from 'onnxruntime-web'
import { createRuntime } from 'transformers.wasm'

const runtime = await createRuntime({ ort })
const model = await runtime.open('distilbert-sst2.gtuf')
const classify = await model.pipeline('text-classification')
console.log(await classify('I love this movie!'))
```

The library downloads nothing, and does not decode image or audio files: an `Image` has pixels, and an `Audio` has samples. To put a repo into one file: `tfcpp pack distilbert-sst2/ distilbert-sst2.gtuf`.

## Supported tasks

The names are those of `transformers`. On the Web, the same tasks run with `onnxruntime-web` or LiteRT.js.

- ✅ works, and was checked with real models
- 🟡 the same code runs it, but no real model was tried yet, so it may need changes

"models" lists those on the Hugging Face Hub that have files for this runtime. Not all of them were tried, and some are laid out in another way. Most of those for LiteRT [need a `config.json` and other files](docs/runtimes.md#repos-with-tflite-graphs) from the original model.

### Text

| Task | ID | Description | ONNX Runtime | LiteRT |
|---|---|---|:---:|:---:|
| [Feature extraction](https://huggingface.co/tasks/feature-extraction) | `feature-extraction` | A vector for a text, for search and comparison | ✅ [models](https://huggingface.co/models?pipeline_tag=feature-extraction&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=feature-extraction&library=tflite) |
| [Fill-mask](https://huggingface.co/tasks/fill-mask) | `fill-mask` | The words that could be in the place of a mask | ✅ [models](https://huggingface.co/models?pipeline_tag=fill-mask&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=fill-mask&library=tflite) |
| [Question answering](https://huggingface.co/tasks/question-answering) | `question-answering` | The part of a text that answers a question | ✅ [models](https://huggingface.co/models?pipeline_tag=question-answering&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=question-answering&library=tflite) |
| [Summarization](https://huggingface.co/tasks/summarization) | `summarization` | A shorter text with what matters | ✅ [models](https://huggingface.co/models?pipeline_tag=summarization&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=summarization&library=tflite) |
| [Text classification](https://huggingface.co/tasks/text-classification) | `text-classification` | A label for a text, or for a pair of texts, as rerankers do | ✅ [models](https://huggingface.co/models?pipeline_tag=text-classification&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=text-classification&library=tflite) |
| [Text generation](https://huggingface.co/tasks/text-generation) | `text-generation` | Goes on with a text, or answers in a chat, with [tool calls](docs/text-generation.md#messages-reasoning-and-tool-calls) and [structured output](docs/text-generation.md#structured-output) | ✅ [models](https://huggingface.co/models?pipeline_tag=text-generation&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=text-generation&library=litert-lm) |
| Text-to-text generation | `text2text-generation` | Makes a text of a text, as the model was trained to do | ✅ [models](https://huggingface.co/models?other=text2text-generation&library=transformers.js) | 🟡 |
| [Token classification](https://huggingface.co/tasks/token-classification) | `token-classification` | A label for each word, such as names of people and places | ✅ [models](https://huggingface.co/models?pipeline_tag=token-classification&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=token-classification&library=tflite) |
| [Translation](https://huggingface.co/tasks/translation) | `translation` | A text in another language | ✅ [models](https://huggingface.co/models?pipeline_tag=translation&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=translation&library=tflite) |
| [Zero-shot classification](https://huggingface.co/tasks/zero-shot-classification) | `zero-shot-classification` | Which of your labels fits a text | ✅ [models](https://huggingface.co/models?pipeline_tag=zero-shot-classification&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=zero-shot-classification&library=tflite) |
| [Decision](https://huggingface.co/models?other=decision-model) | `decision` | Typed questions about a text or JSON, answered with probabilities | ✅ [models](https://huggingface.co/models?other=decision-model&library=transformers.js) | 🟡 [models](https://huggingface.co/models?other=decision-model&library=tflite) |

### Images

| Task | ID | Description | ONNX Runtime | LiteRT |
|---|---|---|:---:|:---:|
| Background removal | `background-removal` | The image with a transparent background | ✅ [models](https://huggingface.co/models?other=background-removal&library=transformers.js) | 🟡 |
| [Depth estimation](https://huggingface.co/tasks/depth-estimation) | `depth-estimation` | How far away each pixel is | ✅ [models](https://huggingface.co/models?pipeline_tag=depth-estimation&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=depth-estimation&library=tflite) |
| [Image classification](https://huggingface.co/tasks/image-classification) | `image-classification` | A label for an image | ✅ [models](https://huggingface.co/models?pipeline_tag=image-classification&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=image-classification&library=tflite) |
| [Image feature extraction](https://huggingface.co/tasks/image-feature-extraction) | `image-feature-extraction` | A vector for an image | ✅ [models](https://huggingface.co/models?pipeline_tag=image-feature-extraction&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=image-feature-extraction&library=tflite) |
| [Image segmentation](https://huggingface.co/tasks/image-segmentation) | `image-segmentation` | A mask for each object or kind of thing | ✅ [models](https://huggingface.co/models?pipeline_tag=image-segmentation&library=transformers.js) | ✅ [models](https://huggingface.co/models?pipeline_tag=image-segmentation&library=tflite) |
| [Image-to-image](https://huggingface.co/tasks/image-to-image) | `image-to-image` | A new image of an image, such as a larger one | ✅ [models](https://huggingface.co/models?pipeline_tag=image-to-image&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=image-to-image&library=tflite) |
| [Object detection](https://huggingface.co/tasks/object-detection) | `object-detection` | Objects with their boxes | ✅ [models](https://huggingface.co/models?pipeline_tag=object-detection&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=object-detection&library=tflite) |
| [Zero-shot image classification](https://huggingface.co/tasks/zero-shot-image-classification) | `zero-shot-image-classification` | Which of your labels fits an image | ✅ [models](https://huggingface.co/models?pipeline_tag=zero-shot-image-classification&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=zero-shot-image-classification&library=tflite) |
| [Zero-shot object detection](https://huggingface.co/tasks/zero-shot-object-detection) | `zero-shot-object-detection` | The boxes of what you describe | ✅ [models](https://huggingface.co/models?pipeline_tag=zero-shot-object-detection&library=transformers.js) | 🟡 |

### Audio

| Task | ID | Description | ONNX Runtime | LiteRT |
|---|---|---|:---:|:---:|
| [Audio classification](https://huggingface.co/tasks/audio-classification) | `audio-classification` | A label for a recording | ✅ [models](https://huggingface.co/models?pipeline_tag=audio-classification&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=audio-classification&library=tflite) |
| [Automatic speech recognition](https://huggingface.co/tasks/automatic-speech-recognition) | `automatic-speech-recognition` | The text of a recording, with [times](docs/speech.md#speech-recognition) | ✅ [models](https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=automatic-speech-recognition&library=tflite) |
| Text to audio | `text-to-audio` | Speech or music for a text | ✅ [models](https://huggingface.co/models?pipeline_tag=text-to-speech&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=text-to-speech&library=tflite) |
| Voice activity detection | `voice-activity-detection` | When someone speaks, also [while the audio comes in](docs/speech.md#voice-activity-detection) | ✅ [models](https://huggingface.co/models?pipeline_tag=voice-activity-detection&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=voice-activity-detection&library=tflite) |
| Zero-shot audio classification | `zero-shot-audio-classification` | Which of your labels fits a recording | ✅ [models](https://huggingface.co/models?other=zero-shot-audio-classification&library=transformers.js) | 🟡 |

### Multimodal

| Task | ID | Description | ONNX Runtime | LiteRT |
|---|---|---|:---:|:---:|
| [Any-to-any](https://huggingface.co/tasks/any-to-any) | `any-to-any` | Text, images and audio in; so far only text out | ✅ [models](https://huggingface.co/models?pipeline_tag=any-to-any&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=any-to-any&library=tflite) |
| [Audio-text-to-text](https://huggingface.co/tasks/audio-text-to-text) | `audio-text-to-text` | Answers about audio | ✅ [models](https://huggingface.co/models?pipeline_tag=audio-text-to-text&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=audio-text-to-text&library=tflite) |
| [Document question answering](https://huggingface.co/tasks/document-question-answering) | `document-question-answering` | Answers about the image of a document | ✅ [models](https://huggingface.co/models?pipeline_tag=document-question-answering&library=transformers.js) | 🟡 |
| [Image-text-to-text](https://huggingface.co/tasks/image-text-to-text) | `image-text-to-text` | Answers about images, also in a [chat](docs/multimodal.md) | ✅ [models](https://huggingface.co/models?pipeline_tag=image-text-to-text&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=image-text-to-text&library=tflite) |
| [Image-to-text](https://huggingface.co/tasks/image-to-text) | `image-to-text` | A description of an image, or the text in it | ✅ [models](https://huggingface.co/models?pipeline_tag=image-to-text&library=transformers.js) | 🟡 [models](https://huggingface.co/models?pipeline_tag=image-to-text&library=tflite) |

Models for LiteRT are `.tflite` graphs, and for text generation also `.litertlm` files; [Runtimes](docs/runtimes.md#litert) says which graphs work. For a task or a model that is missing, an application can [add its own](include/transformers/registry.h).

## Documentation

| | |
|---|---|
| [Building](docs/building.md) | options, targets, the Web, platforms |
| [Text generation](docs/text-generation.md) | chats, tool calls, structured output, caches |
| [Images, audio and text](docs/multimodal.md) | models that see and hear |
| [Speech](docs/speech.md) | recognition, voice activity, text to speech |
| [Runtimes](docs/runtimes.md) | ONNX Runtime, LiteRT, and graphs without a pipeline |
| [Web](docs/web.md), [Node.js and React Native](docs/javascript.md) | the JavaScript API |
| [Python](docs/python.md) | the Python package |
| [HTTP server](docs/serve.md) | `tfcpp serve`, for clients of the OpenAI API |
| [Performance](docs/performance.md), [benchmarks](docs/benchmarks.md) | what to choose, and what it brings |
| [Development](docs/development.md) | where things are, adding models, tests |

The API reference is made of the comments in [include/transformers](include/transformers): `cmake -S docs -B build-docs && cmake --build build-docs`.

## Contributing

Reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Problems with security go to the [maintainers in private](SECURITY.md).

## License

Apache-2.0. Third-party code has its own licenses: [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) has those of all that can be part of a build, so keep it with programs that you distribute. The prompts of the decision models in `src/models/decision` follow [open-jev](https://github.com/nico-martin/open-jev) ([license](third_party/open-jev/LICENSE)) and the chat templates of the models.

---

<p align="center">
  <a href="https://bricks.tools">
    <img width="90px" src="https://avatars.githubusercontent.com/u/17320237?s=200&v=4">
  </a>
  <p align="center">
    Built and maintained by <a href="https://bricks.tools">BRICKS</a>.
  </p>
</p>
