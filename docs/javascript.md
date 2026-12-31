# Node.js and React Native

| | npm package |
|---|---|
| Node.js and Electron | [`@fugood/transformers.node`](https://www.npmjs.com/package/@fugood/transformers.node) |
| React Native | [`transformers.rn`](https://www.npmjs.com/package/transformers.rn) |
| [Web](web.md) | [`transformers.wasm`](https://www.npmjs.com/package/transformers.wasm) |

They have the same interface, the first two with the native library below it. [Building](#building) says how to make them.

```js
import { createRuntime } from '@fugood/transformers.node' // or 'transformers.rn'

const runtime = await createRuntime() // or { library: '/path/to/libonnxruntime.so' }
const model = await runtime.open('/models/whisper-tiny.gtuf') // or the directory of a repo
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ $file: '/recordings/one.wav' }, { language: 'en' })
```

- `open()` takes a path. The package does not download models.
- An audio can be `{ data, sampling_rate }` or `{ $file: path }` with a WAV, MP3 or FLAC file, and an image `{ data, width, height }` or `{ $file: path }` with a JPEG or PNG file. Files are decoded on the thread that runs the model.
- A chat with tools is `{ messages, tools, add_generation_prompt: true }`. `model.chatText()` returns the text that the model gets for it.
- `signal`, of an `AbortController`, ends the run early, also while the model reads a long prompt. Tasks that make text return what they have until then, and others reject with the reason of the signal. It is not there on the Web, where a page can use `on_text` for text.
- Calls of one pipeline run one after another.
- `providers` has the names that ONNX Runtime knows, such as `'CoreML'` or `{ name: 'QNN', options: { backend_path: 'libQnnHtp.so' } }`. `runtime.registerProvider('QNNExecutionProvider', 'libonnxruntime_providers_qnn.so')` loads one that is a library of its own, as in C++ `Backend::register_provider()`.
- `context_dir` is a directory for the graphs that a GTUF file has for an NPU, such as Qualcomm's. They are written there once, and the library never deletes them. Without it, loading such a model takes much more memory.
- For `phonemize`, which is a function in C++, pass `phonemes: { '<text>': '<phonemes>' }` with an entry for each text that the model asks for.

[index.d.ts](../bindings/common/index.d.ts) has all types, and [tasks.d.ts](../bindings/common/tasks.d.ts) the input, options and output of each task. A program can use them by name:

```ts
import type { Pipeline, Tasks, TextGenerationOptions } from '@fugood/transformers.node'

let transcribe: Pipeline<'automatic-speech-recognition'>
type Transcript = Tasks['automatic-speech-recognition']['output']
```

A task whose name is only known when the program runs needs `name as Task`.

## Audio that is still coming

```js
const detect = await model.pipeline('voice-activity-detection')
const stream = await detect.stream(16000, { min_silence_duration: 0.5 })
const { events, speaking } = await stream.push(samples) // a Float32Array of any length
await stream.finish()
```

`type` of an event is `start`, `speech` or `end`, and `samples` is the audio of it. This works on the Web as well.

## Voices

```js
const speak = await model.pipeline('text-to-audio')
await speak('Hello there.', { voice: 'af_heart' }) // a file in voices/ of the model, also in a GTUF file

// Chatterbox speaks like a recording. Listening to it takes a while, so do that once for a voice that is used again.
const speaker = await speak.createSpeaker({ $file: 'amy.wav' }) // or { data, sampling_rate: 24000 }
await speak('Hello there.', { speaker })
```

`speaker` is a `Uint8Array` with the contents of a file, so it can be stored anywhere and used later, by the same model in any dtype. Nothing has to be released. In Node.js and React Native, `createSpeaker(recording, { path })` writes the file as well, and `{ speaker: { $file: path } }` reads it. On the Web, voices that are recordings, such as `default` of Chatterbox, cannot be chosen by name: decode them, and use `createSpeaker()` or `speaker_audio`.

## Keep what was computed

```js
import { AutoCache, createRuntime } from '@fugood/transformers.node'

const cache = new AutoCache()
await generate(instructions, { cache, max_new_tokens: 1 })
await generate(instructions + question, { cache }) // computes only what is new
cache.reused // how many tokens of that prompt it had
await cache.save({ path: 'instructions.safetensors' }) // or, without a path, returns a Uint8Array

// later, or in another process
const loaded = await AutoCache.load({ $file: 'instructions.safetensors' }) // or the Uint8Array
```

Each chat can have a cache of its own, with any pipeline of the same model. One call at a time can use it. `clear()` frees its memory, and `release()` the cache itself. Instead of an `AutoCache` it can be a `DynamicCache` or a `StaticCache({ max_cache_len })`: [Caches](text-generation.md#caches) says which models take them, and what is in a file. On the Web there are only the bytes.

## The runtime

In Node.js and Electron the package uses the library of [onnxruntime-node](https://www.npmjs.com/package/onnxruntime-node) 1.31 or later when it is installed. Both can be used in one process, as the library is loaded only once. `onnxruntime-node` has none for macOS on x64, so there you give the path of one as `library`.

An Android app gets ONNX Runtime from Maven. `transformersCpp.onnxruntime` in `gradle.properties` changes the package, or leaves it out with `none`. For the Qualcomm NPU, add `com.qualcomm.qti:onnxruntime-android-qnn` and `com.qualcomm.qti:qnn-runtime` to the app and call `runtime.registerProvider()`, as described above; the [documentation of the QNN execution provider](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#pre-built-packages) says which versions belong together. On iOS and tvOS it comes from the pod `onnxruntime-c` 1.31 or later. CocoaPods has only 1.30 so far, so the Podfile of the app has to name another source, such as `pod 'onnxruntime-c', :git => 'https://github.com/mybigday/bricks-onnxruntime-ios.git', :tag => 'v1.31.1'`.

## Building

```sh
npm install && npm run build:node && npm run test:node
npm run build:web # with Emscripten: bindings/web/dist
bindings/react-native/ios/build.sh # on a Mac: TransformersCpp.xcframework, which the pod needs
npm run pack # all packages, or: npm run pack -- --partial transformers.rn
```

`packages/` has what is different in each package, and `pack.mjs` there puts it together with the files that they share. `--partial` leaves out what is not built, such as the libraries of other platforms. Android builds the library with the app.

The workflow `npm.yml` builds the packages for all platforms.

## Other languages

These and the package for [Python](python.md) are built on the C interface in [tfcpp.h](../bindings/c/tfcpp.h), where inputs, options and results are JSON. `-DTFCPP_BINDING_C_SHARED=ON` makes a library of it that other languages can load.
