# transformers.rn

[![CI](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/mybigday/transformers.cpp/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/transformers.rn.svg)](https://www.npmjs.com/package/transformers.rn)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/mybigday/transformers.cpp/blob/main/LICENSE)

Runs the models of [transformers.js](https://github.com/huggingface/transformers.js) on the device, in React Native apps for Android, iOS and tvOS. It is the React Native binding of [transformers.cpp](https://github.com/mybigday/transformers.cpp): tokenizers, processing of images and audio, and decoding are in C++, on the threads of the library and not on that of JavaScript.

- **Many tasks, one interface**: chat, speech recognition, voice activity, text to speech, embeddings, classification, detection, segmentation, and models that see and hear.
- **Models as they are**: a repo in the layout of transformers.js, or the same repo in one [`.gtuf` file](https://github.com/mybigday/transformers.cpp/blob/main/docs/gtuf.md). Weights are mapped from the file, not copied.
- **Text as it is written**, tool calls, chat templates, caches that are kept between turns, and runs that can be stopped at any time.
- **Works offline**: nothing leaves the device.
- **Your choice of runtime**: ONNX Runtime comes with the app, and its execution providers can use the GPU or NPU.

## Installation

```sh
npm install transformers.rn
```

It has native code, so build the app again. It does not run in Expo Go; use a [development build](https://docs.expo.dev/develop/development-builds/introduction/) there.

### iOS and tvOS

They need version 15.1 or later. The package has the compiled library; ONNX Runtime comes from the pod `onnxruntime-c` 1.31 or later. CocoaPods has only 1.30 so far, so name another source in the target of your `Podfile`:

```ruby
pod 'onnxruntime-c', :git => 'https://github.com/mybigday/bricks-onnxruntime-ios.git', :tag => 'v1.31.1'
```

```sh
cd ios && pod install
```

### Android

It needs Android 7 (API 24) or later. The library is compiled with the app, which needs the NDK and CMake of the Android SDK, and downloads the sources of PCRE2 and utf8proc from GitHub. The first build takes some minutes; `reactNativeArchitectures=arm64-v8a` in `android/gradle.properties` makes it faster while you develop.

ONNX Runtime comes from Maven. A line in `android/gradle.properties` names another build of it, 1.31 or later, or leaves it out when the app has one already:

```properties
transformersCpp.onnxruntime=none
```

## Quick start

```js
import { AutoCache, createRuntime } from 'transformers.rn'

const runtime = await createRuntime()
const model = await runtime.open(`${directory}/whisper-tiny`) // a directory, or a .gtuf file
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ $file: `${directory}/recording.wav` }, { language: 'en' })
```

Paths are those of the file system, without `file://`. Types for TypeScript are part of the package.

## Examples

### Chat, with the text as it is written

```js
const model = await runtime.open(`${directory}/SmolLM2-135M-Instruct`)
const chat = await model.pipeline('text-generation', { dtype: 'q4' })

const cache = new AutoCache()
const messages = [{ role: 'user', content: 'What is the capital of France?' }]
const { text, message } = await chat(
  { messages, add_generation_prompt: true },
  { max_new_tokens: 128, on_text: (piece) => setAnswer((old) => old + piece), cache },
)
messages.push(message) // for the next turn, which computes only what is new
```

`tools` next to `messages` lets the model call functions. The calls are then in `message.tool_calls`, whatever the format of the model is.

### Embeddings

```js
const model = await runtime.open(`${directory}/all-MiniLM-L6-v2`)
const embed = await model.pipeline('feature-extraction', { dtype: 'q8' })
const [a, b] = await embed(['A cat sits outside', 'A kitten is in the garden'], { pooling: 'mean', normalize: true })
const similarity = a.data.reduce((sum, x, i) => sum + x * b.data[i], 0)
```

An array of inputs gives an array of outputs.

### Images

```js
const model = await runtime.open(`${directory}/detr-resnet-50`)
const detect = await model.pipeline('object-detection', { dtype: 'q8' })
const objects = await detect({ $file: photo }, { threshold: 0.9 }) // [{ label, score, box: { xmin, ymin, xmax, ymax } }, ...]
```

`$file` can be a JPEG or PNG file, and for audio a WAV, MP3 or FLAC file. What you have in memory is `{ data, width, height }` or `{ data, sampling_rate }`.

### Audio that is still coming

```js
const model = await runtime.open(`${directory}/silero-vad`)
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
const transcribe = await model.pipeline('automatic-speech-recognition', { providers: ['CoreML'] }) // iOS
```

**Qualcomm NPU** (Android on arm64): add `com.qualcomm.qti:onnxruntime-android-qnn` and `com.qualcomm.qti:qnn-runtime` to the dependencies in `android/app/build.gradle`, next to the `onnxruntime-android` that this package brings. The [documentation of the QNN execution provider](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#pre-built-packages) says which versions belong together.

```js
runtime.registerProvider('QNNExecutionProvider', 'libonnxruntime_providers_qnn.so')
const model = await runtime.open(path) // a model that was made for the NPU
const transcribe = await model.pipeline('automatic-speech-recognition', {
  providers: [{ name: 'QNN', options: { backend_path: 'libQnnHtp.so' } }],
  context_dir: `${cache}/npu`, // a directory of the app, for .gtuf files with graphs that are compiled for the NPU
})
```

Which providers there are depends on the ONNX Runtime of the app, and which are fast on the model, so measure both. See also [Runtimes](https://github.com/mybigday/transformers.cpp/blob/main/docs/runtimes.md).

## Models

Most models that work with transformers.js work here, such as those of [onnx-community](https://huggingface.co/onnx-community) and [others on the Hugging Face Hub](https://huggingface.co/models?library=transformers.js). This package does not download them. Use a library for files, such as `expo-file-system` or `@dr.pogodin/react-native-fs`, and keep the names and directories of the repo. A [`.gtuf` file](https://github.com/mybigday/transformers.cpp/blob/main/docs/gtuf.md) is easier here, as it is only one download. `dtype` chooses the files, such as `"q8"` and `"q4"`; a phone needs small ones.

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

| | |
|---|---|
| React Native | tested with 0.85 |
| iOS | arm64, and simulators on arm64 and x64 |
| tvOS | arm64, and simulators on arm64 and x64 |
| Android | arm64-v8a, armeabi-v7a, x86_64 and x86 |

## Documentation

- [Guide for Node.js and React Native](https://github.com/mybigday/transformers.cpp/blob/main/docs/javascript.md)
- [Text generation](https://github.com/mybigday/transformers.cpp/blob/main/docs/text-generation.md), [images, audio and text](https://github.com/mybigday/transformers.cpp/blob/main/docs/multimodal.md), [speech](https://github.com/mybigday/transformers.cpp/blob/main/docs/speech.md)
- [Performance](https://github.com/mybigday/transformers.cpp/blob/main/docs/performance.md) and [benchmarks](https://github.com/mybigday/transformers.cpp/blob/main/docs/benchmarks.md)
- For other platforms: [@fugood/transformers.node](https://www.npmjs.com/package/@fugood/transformers.node) for Node.js and Electron, [transformers.wasm](https://www.npmjs.com/package/transformers.wasm) for the Web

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
