# transformers.wasm

[![CI](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/transformers.wasm.svg)](https://www.npmjs.com/package/transformers.wasm)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/mybigday/transformers.cpp/blob/main/LICENSE)

Runs the models of [transformers.js](https://github.com/huggingface/transformers.js) in the browser. It is [transformers.cpp](https://github.com/mybigday/transformers.cpp) as WebAssembly: the same C++ code as in the native packages does the tokenizers, processing of images and audio, and decoding, and the runtime of your page runs the graphs.

- **Many tasks, one interface**: chat, speech recognition, voice activity, text to speech, embeddings, classification, detection, segmentation, and models that see and hear.
- **Your choice of runtime**: ONNX Runtime Web for `.onnx`, LiteRT.js for `.tflite`, or both. The page brings it, so there is no second copy.
- **CPU, WebGPU and WebNN**: caches stay in the memory of the device between the steps.
- **Models as they are**: the files of a repo, or the same repo in one [`.gtuf` file](https://github.com/mybigday/transformers.cpp/blob/main/docs/gtuf.md), from a URL or from the disk of the user.

## Installation

```sh
npm install transformers.wasm onnxruntime-web
```

## Quick start

```js
import * as ort from 'onnxruntime-web'
import { AutoCache, createRuntime } from 'transformers.wasm'

const runtime = await createRuntime({ ort })

const repo = 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/'
const names = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'onnx/model_quantized.onnx']
const model = await runtime.open(Object.fromEntries(names.map((name) => [name, repo + name])))

const embed = await model.pipeline('feature-extraction', { dtype: 'q8' })
const [a, b] = await embed(['A cat sits outside', 'A kitten is in the garden'], { pooling: 'mean', normalize: true })
const similarity = a.data.reduce((sum, x, i) => sum + x * b.data[i], 0)
```

`open()` takes the files of a repo by name, as here, or one `.gtuf` file. Each can be a URL, a `File` or a `Blob`. Types for TypeScript are part of the package.

## Examples

### Chat, with the text as it is written

```js
const model = await runtime.open('/models/SmolLM2-135M-Instruct.gtuf')
const chat = await model.pipeline('text-generation', { dtype: 'q4' })

const cache = new AutoCache()
const messages = [{ role: 'user', content: 'What is the capital of France?' }]
const { text, message } = await chat(
  { messages, add_generation_prompt: true },
  { max_new_tokens: 128, on_text: (piece) => (output.textContent += piece), cache },
)
messages.push(message) // for the next turn, which computes only what is new
```

`tools` next to `messages` lets the model call functions. The calls are then in `message.tool_calls`, whatever the format of the model is.

### Speech recognition

```js
const model = await runtime.open('/models/whisper-tiny.gtuf')
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })

const context = new AudioContext({ sampleRate: 16000 })
const audio = await context.decodeAudioData(await file.arrayBuffer())
const { text } = await transcribe({ data: audio.getChannelData(0), sampling_rate: 16000 }, { language: 'en' })
```

### Images

```js
const model = await runtime.open('/models/detr-resnet-50.gtuf')
const detect = await model.pipeline('object-detection', { dtype: 'q8' })
const image = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height)
const objects = await detect(image, { threshold: 0.9 }) // [{ label, score, box: { xmin, ymin, xmax, ymax } }, ...]
```

### Audio that is still coming

```js
const model = await runtime.open('/models/silero-vad.gtuf')
const detect = await model.pipeline('voice-activity-detection')
const stream = await detect.stream(16000, { min_silence_duration: 0.5 })

// for each part of the microphone, a Float32Array of any length
const { events, speaking } = await stream.push(samples)
for (const event of events) {
  if (event.type === 'end') console.log('speech from', event.segment.start, 'to', event.segment.end, 'seconds')
}
await stream.finish()
```

### Only a graph

```js
const session = await model.load('onnx/model_quantized.onnx')
const outputs = await session.run({ input_ids: new ort.Tensor('int64', ids, [1, ids.length]) })
await session.release()
```

Call `release()` on what `pipeline()` and `load()` return, and `close()` on the model, to free their memory.

## WebGPU and WebNN

```js
import * as ort from 'onnxruntime-web/webgpu'

const generate = await model.pipeline('text-generation', { dtype: 'q4f16', providers: ['webgpu'] })
```

For the CPU, import `onnxruntime-web` or the smaller `onnxruntime-web/wasm`. For WebNN, import `onnxruntime-web` and use `{ name: 'webnn', options: { deviceType: 'npu' } }`. The [guide for the Web](https://github.com/mybigday/transformers.cpp/blob/main/docs/web.md) says what each can do.

## LiteRT.js

```js
import * as litert from '@litertjs/core'
import { createRuntime } from 'transformers.wasm'

await litert.loadLiteRt('/litert/wasm/') // where your server has the files of @litertjs/core/wasm
const runtime = await createRuntime({ litert })
```

## The files

| | Size | For |
|---|---|---|
| `tfcpp.jspi.wasm` | 3.6 MB | browsers with JavaScript Promise Integration |
| `tfcpp.asyncify.wasm` | 6.6 MB | all others |

A page loads only the one that it needs. Bundlers such as Vite find them by themselves. If yours does not, or if they are on another server, say where they are:

```js
const runtime = await createRuntime({ ort, locateFile: (file) => `https://cdn.example.com/${file}` })
```

ONNX Runtime Web uses more than one thread only if the page is [cross-origin isolated](https://developer.mozilla.org/docs/Web/API/Window/crossOriginIsolated).

## Models

Most models that work with transformers.js work here, such as those of [onnx-community](https://huggingface.co/onnx-community) and [others on the Hugging Face Hub](https://huggingface.co/models?library=transformers.js). `dtype` chooses the files, such as `"q8"`, `"q4"` and `"q4f16"`, if the repo has them.

## Supported tasks

The names and options are those of Hugging Face `transformers`.

| | Tasks |
|---|---|
| Text | `text-generation`, `text2text-generation`, `summarization`, `translation`, `feature-extraction`, `fill-mask`, `question-answering`, `text-classification`, `token-classification`, `zero-shot-classification`, `decision` |
| Audio | `automatic-speech-recognition`, `voice-activity-detection`, `text-to-audio`, `audio-classification`, `zero-shot-audio-classification` |
| Images | `image-classification`, `object-detection`, `image-segmentation`, `depth-estimation`, `background-removal`, `image-to-image`, `image-feature-extraction`, `zero-shot-image-classification`, `zero-shot-object-detection` |
| Multimodal | `image-text-to-text`, `audio-text-to-text`, `any-to-any`, `image-to-text`, `document-question-answering` |

The [table of tasks](https://github.com/mybigday/transformers.cpp#supported-tasks) says what each does and links to models for it.

## Documentation

- [Guide for the Web](https://github.com/mybigday/transformers.cpp/blob/main/docs/web.md)
- [Text generation](https://github.com/mybigday/transformers.cpp/blob/main/docs/text-generation.md), [images, audio and text](https://github.com/mybigday/transformers.cpp/blob/main/docs/multimodal.md), [speech](https://github.com/mybigday/transformers.cpp/blob/main/docs/speech.md)
- For other platforms: [@fugood/transformers.node](https://www.npmjs.com/package/@fugood/transformers.node) for Node.js and Electron, [transformers.rn](https://www.npmjs.com/package/transformers.rn) for React Native

## License

Apache-2.0. [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) has the licenses of the code that is part of this package. Models have licenses of their own.

---

<p align="center">
  <a href="https://bricks.tools">
    <img width="90px" src="https://avatars.githubusercontent.com/u/17320237?s=200&v=4">
  </a>
  <p align="center">
    Built and maintained by <a href="https://bricks.tools">BRICKS</a>.
  </p>
</p>
