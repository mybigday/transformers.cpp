# @fugood/transformers.node

Runs the models of [transformers.js](https://github.com/huggingface/transformers.js) natively in Node.js and Electron. It is the package of [transformers.cpp](https://github.com/mybigday/transformers.cpp) for them.

```sh
npm install @fugood/transformers.node onnxruntime-node
```

```js
import { createRuntime } from '@fugood/transformers.node'

const runtime = await createRuntime()
const model = await runtime.open('/models/whisper-tiny') // the directory of a repo, or a .gtuf file
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ $file: '/recordings/one.wav' }, { language: 'en' })
```

It has compiled libraries for Linux (glibc 2.28 or later), macOS and Windows, each on x64 and arm64.

The runtime is not part of it. ONNX Runtime comes from `onnxruntime-node` 1.31 or later, or from `createRuntime({ library: '/path/to/libonnxruntime.so' })`. `onnxruntime-node` has no library for macOS on x64, so there you need `library`. For LiteRT, use `createRuntime({ runtime: 'litert', library })`.

[Guide](https://github.com/mybigday/transformers.cpp/blob/main/docs/javascript.md) · [Tasks and models](https://github.com/mybigday/transformers.cpp#readme)

Apache-2.0, with the [notices of third parties](THIRD_PARTY_NOTICES.txt). Not affiliated with Hugging Face.
