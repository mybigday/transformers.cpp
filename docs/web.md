# Web

The page brings the runtime, and all tasks work as they do natively. The npm package is [`transformers.wasm`](https://www.npmjs.com/package/transformers.wasm). [Building](building.md#for-the-web) says how to make the files, and [transformers.d.mts](../bindings/web/transformers.d.mts) describes all options.

```js
import * as ort from 'onnxruntime-web'
import { createRuntime } from 'transformers.wasm'

const runtime = await createRuntime({ ort })
const model = await runtime.open('whisper-tiny.gtuf') // a URL, a File, or { name: File or URL, ... }
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ data: samples, sampling_rate: 16000 }, { language: 'en' })

const session = await model.load('onnx/encoder_model.onnx') // or only a graph
const outputs = await session.run({ input_features: tensor })
```

- An array of inputs gives an array of outputs, and an array of messages is a chat. Images are `{ data, width, height }`, such as `ImageData`.
- Options have the names of `transformers`, such as `max_new_tokens` and `top_k`. `on_text: (text) => ...` gets text as it is made, and ends it by returning `false`. `reuse_cache: true` keeps the cache of a chat for its next turn, and [`saveCache()`](javascript.md#keep-what-was-computed) returns it, for example to store it.
- Call `release()` on what `pipeline()` and `load()` return, and `close()` on the model.
- The pipelines make the WebAssembly file larger: 3.5 MB instead of 0.3 MB (1.1 MB with gzip). `-DTFCPP_PIPELINES=OFF` leaves them out.

Choose the entry of ONNX Runtime Web by the provider. This is what we saw with version 1.31.1:

- For the CPU, import `onnxruntime-web/wasm`, which is also the smallest, or `onnxruntime-web`.
- For WebGPU, import `onnxruntime-web/webgpu`. With `onnxruntime-web`, the provider `webgpu` gave wrong tokens for a q8 model (SmolLM2). This was on a software GPU.
- The CPU of `onnxruntime-web/webgpu` has no `GatherBlockQuantized` for some models, such as GLiNER2.5 in q4f16, so do not use this entry for the CPU only.
- For WebNN, import `onnxruntime-web` or `onnxruntime-web/all`.

## WebGPU and WebNN

`{ providers: ['webgpu'] }` runs a pipeline or a graph on the GPU. Pipelines keep there what the next run needs, such as key/value caches, and free it. Graphs of `load()` return tensors on the CPU; with `output_location: 'gpu-buffer'` they stay on the GPU, and the page has to call `dispose()` of each. Inputs can be on the GPU too, with `ort.Tensor.fromGpuBuffer()`.

`{ providers: [{ name: 'webnn', options: { deviceType: 'npu' } }] }` does the same with WebNN, where such tensors are at `'ml-tensor'`. WebNN runs only operators whose sizes are all known when the graph is loaded, and ONNX Runtime runs the rest on the CPU. So a decoder needs a cache of a fixed length, and only outputs of a fixed size stay on the device. Beam search selects on the CPU. In Chrome 159, `ScatterElements` with places that are not constant is not possible on `deviceType: 'cpu'`, and ONNX Runtime 1.31.1 then never finishes loading.

In Node.js, use the [native package](javascript.md), which has WebGPU as well: `{ providers: ['WebGPU'] }`. The files for the Web also run there, with `onnxruntime-node` in the place of `onnxruntime-web`, if `locateFile` returns a `blob:` URL of the .wasm file.

## LiteRT.js

For `.tflite` graphs, use [LiteRT.js](https://www.npmjs.com/package/@litertjs/core), or both runtimes:

```js
import * as litert from '@litertjs/core'

await litert.loadLiteRt('/node_modules/@litertjs/core/wasm/')
const runtime = await createRuntime({ litert })
```

It cannot change the shape of an input, so a dimension that is left open is 1. `.litertlm` files do not run on the Web yet.
