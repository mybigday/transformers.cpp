# @fugood/transformers.node

[![CI](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/@fugood/transformers.node.svg)](https://www.npmjs.com/package/@fugood/transformers.node)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/mybigday/transformers.cpp/blob/main/LICENSE)

Runs the models of [transformers.js](https://github.com/huggingface/transformers.js) natively in Node.js and Electron. It is the Node.js binding of [transformers.cpp](https://github.com/mybigday/transformers.cpp): tokenizers, processing of images and audio, and decoding are in C++, on the threads of the library and not on that of JavaScript.

- **Many tasks, one interface**: chat, speech recognition, voice activity, text to speech, embeddings, classification, detection, segmentation, and models that see and hear.
- **Models as they are**: a repo in the layout of transformers.js, or the same repo in one [`.gtuf` file](https://github.com/mybigday/transformers.cpp/blob/main/docs/gtuf.md). Weights are mapped from the file, not copied.
- **Text as it is written**, tool calls, chat templates, caches that are kept between turns, and runs that can be stopped at any time.
- **Compiled for all common platforms**: Linux, macOS and Windows, each on x64 and arm64. Nothing is compiled when you install it.
- **Your choice of runtime**: ONNX Runtime or LiteRT, loaded at run time.

## Installation

```sh
npm install @fugood/transformers.node onnxruntime-node
```

`onnxruntime-node` 1.31 or later brings ONNX Runtime. An application can use both packages in one process, as the library is loaded only once.

## Quick start

Get a model, for example with the [CLI of Hugging Face](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
hf download onnx-community/whisper-tiny --local-dir models/whisper-tiny
```

```js
import { AutoCache, createRuntime } from '@fugood/transformers.node'

const runtime = await createRuntime()
const model = await runtime.open('models/whisper-tiny') // a directory, or a .gtuf file
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ $file: 'recording.wav' }, { language: 'en' })
console.log(text)
```

`require('@fugood/transformers.node')` works too, and types for TypeScript are part of the package.

## Examples

### Chat, with the text as it is written

```js
const model = await runtime.open('models/SmolLM2-135M-Instruct')
const chat = await model.pipeline('text-generation', { dtype: 'q4' })

const cache = new AutoCache()
const messages = [{ role: 'user', content: 'What is the capital of France?' }]
const { text, message } = await chat(
  { messages, add_generation_prompt: true },
  { max_new_tokens: 128, on_text: (piece) => process.stdout.write(piece), cache },
)
messages.push(message) // for the next turn, which computes only what is new
```

`tools` next to `messages` lets the model call functions. The calls are then in `message.tool_calls`, whatever the format of the model is.

### Embeddings

```js
const model = await runtime.open('models/all-MiniLM-L6-v2')
const embed = await model.pipeline('feature-extraction', { dtype: 'q8' })
const [a, b] = await embed(['A cat sits outside', 'A kitten is in the garden'], { pooling: 'mean', normalize: true })
const similarity = a.data.reduce((sum, x, i) => sum + x * b.data[i], 0)
```

An array of inputs gives an array of outputs.

### Images

```js
const model = await runtime.open('models/detr-resnet-50')
const detect = await model.pipeline('object-detection', { dtype: 'q8' })
for (const { label, score, box } of await detect({ $file: 'street.jpg' }, { threshold: 0.9 })) {
  console.log(label, score, box.xmin, box.ymin, box.xmax, box.ymax)
}
```

`$file` can be a JPEG or PNG file, and for audio a WAV, MP3 or FLAC file. What you have in memory is `{ data, width, height }` or `{ data, sampling_rate }`.

### Audio that is still coming

```js
const model = await runtime.open('models/silero-vad')
const detect = await model.pipeline('voice-activity-detection')
const stream = await detect.stream(16000, { min_silence_duration: 0.5 })

// for each part of the microphone, a Float32Array of any length
const { events, speaking } = await stream.push(samples)
for (const event of events) {
  if (event.type === 'end') console.log('speech from', event.segment.start, 'to', event.segment.end, 'seconds')
}
await stream.finish()
```

### Stop a run, and free the memory

```js
const controller = new AbortController()
const answer = chat('Once upon a time', { max_new_tokens: 1000, signal: controller.signal })
setTimeout(() => controller.abort(), 1000)
console.log((await answer).text) // what was written until then

await chat.release()
await model.close()
```

## GPU and NPU

`providers` has the execution providers of ONNX Runtime in order of preference. The CPU always comes last.

```js
const generate = await model.pipeline('text-generation', { providers: ['WebGPU'] })
```

Caches and other values that the next step needs stay in the memory of the device. Which providers there are depends on your ONNX Runtime; `runtime.registerProvider(name, library)` loads one that is a library of its own. For the Qualcomm NPU, that is a [package of Qualcomm](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#pre-built-packages):

```js
runtime.registerProvider('QNNExecutionProvider', '/path/to/libonnxruntime_providers_qnn.so')
const onNpu = await model.pipeline('text-generation', { providers: [{ name: 'QNN', options: { backend_path: 'libQnnHtp.so' } }] })
```

See also [Runtimes](https://github.com/mybigday/transformers.cpp/blob/main/docs/runtimes.md).

## Models

Most models that work with transformers.js work here, such as those of [onnx-community](https://huggingface.co/onnx-community) and [others on the Hugging Face Hub](https://huggingface.co/models?library=transformers.js). This package does not download them: `runtime.open()` takes the path of a directory or a file. `dtype` chooses the files, such as `"fp32"`, `"fp16"`, `"q8"` and `"q4"`, if the repo has them.

## Supported tasks

The names and options are those of Hugging Face `transformers`.

| | Tasks |
|---|---|
| Text | `text-generation`, `text2text-generation`, `summarization`, `translation`, `feature-extraction`, `fill-mask`, `question-answering`, `text-classification`, `token-classification`, `zero-shot-classification`, `decision` |
| Audio | `automatic-speech-recognition`, `voice-activity-detection`, `text-to-audio`, `audio-classification`, `zero-shot-audio-classification` |
| Images | `image-classification`, `object-detection`, `image-segmentation`, `depth-estimation`, `background-removal`, `image-to-image`, `image-feature-extraction`, `zero-shot-image-classification`, `zero-shot-object-detection` |
| Multimodal | `image-text-to-text`, `audio-text-to-text`, `any-to-any`, `image-to-text`, `document-question-answering` |

The [table of tasks](https://github.com/mybigday/transformers.cpp#supported-tasks) says what each does and links to models for it.

## Platforms

| | x64 | arm64 |
|---|---|---|
| Linux, glibc 2.28 or later | ✅ | ✅ |
| macOS 13.3 or later | ⚠️ needs an ONNX Runtime of your own | ✅ |
| Windows | ✅ | ✅ |

It needs Node.js 18 or later, or an Electron with it.

- **macOS on x64**: `onnxruntime-node` has no library for it, so give the path of one: `createRuntime({ library: '/path/to/libonnxruntime.dylib' })`. This also works elsewhere, for an ONNX Runtime that you built yourself.
- **LiteRT**: `createRuntime({ runtime: 'litert', library: '/path/to/libLiteRt.so' })` runs `.tflite` and `.litertlm` models.
- **Electron**: keep the `.node` file and `onnxruntime-node` out of the asar archive, for example with `asarUnpack`.

## Documentation

- [Guide for Node.js and React Native](https://github.com/mybigday/transformers.cpp/blob/main/docs/javascript.md)
- [Text generation](https://github.com/mybigday/transformers.cpp/blob/main/docs/text-generation.md), [images, audio and text](https://github.com/mybigday/transformers.cpp/blob/main/docs/multimodal.md), [speech](https://github.com/mybigday/transformers.cpp/blob/main/docs/speech.md)
- [Performance](https://github.com/mybigday/transformers.cpp/blob/main/docs/performance.md) and [benchmarks](https://github.com/mybigday/transformers.cpp/blob/main/docs/benchmarks.md)
- For other platforms: [transformers.rn](https://www.npmjs.com/package/transformers.rn) for React Native, [transformers.wasm](https://www.npmjs.com/package/transformers.wasm) for the Web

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
