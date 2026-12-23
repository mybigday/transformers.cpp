# Web

The page brings the runtime, and all tasks work as they do natively. [Building](building.md#for-the-web) says how to make the files, and the comments in [transformers.mjs](../bindings/web/transformers.mjs) describe all options.

```js
import * as ort from 'onnxruntime-web'
import { createRuntime } from './transformers.mjs'

const runtime = await createRuntime({ ort })
const model = await runtime.open('whisper-tiny.gtuf') // a URL, a File, or { name: File or URL, ... }
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ data: samples, sampling_rate: 16000 }, { language: 'en' })

const session = await model.load('onnx/encoder_model.onnx') // or only a graph
const outputs = await session.run({ input_features: tensor })
```

- An array of inputs gives an array of outputs, and an array of messages is a chat. Images are `{ data, width, height }`, such as `ImageData`.
- Options have the names of `transformers`, such as `max_new_tokens` and `top_k`. `on_text: (text) => ...` gets text as it is made, and ends it by returning `false`. `reuse_cache: true` keeps the cache of a chat for its next turn.
- Call `release()` on what `pipeline()` and `load()` return, and `close()` on the model.
- The pipelines make the WebAssembly file larger: 3.5 MB instead of 0.3 MB (1.1 MB with gzip). `-DTFCPP_PIPELINES=OFF` leaves them out.

For `.tflite` graphs, use [LiteRT.js](https://www.npmjs.com/package/@litertjs/core), or both runtimes:

```js
import * as litert from '@litertjs/core'

await litert.loadLiteRt('/node_modules/@litertjs/core/wasm/')
const runtime = await createRuntime({ litert })
```

It cannot change the shape of an input, so a dimension that is left open is 1. `.litertlm` files do not run on the Web yet.
