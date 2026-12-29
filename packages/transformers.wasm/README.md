# transformers.wasm

Runs the models of [transformers.js](https://github.com/huggingface/transformers.js) on the Web. It is the package of [transformers.cpp](https://github.com/mybigday/transformers.cpp) for browsers.

```sh
npm install transformers.wasm onnxruntime-web
```

```js
import * as ort from 'onnxruntime-web'
import { createRuntime } from 'transformers.wasm'

const runtime = await createRuntime({ ort })
const model = await runtime.open('/models/whisper-tiny.gtuf') // a URL, a File, or { name: File or URL, ... }
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ data: samples, sampling_rate: 16000 }, { language: 'en' })
```

The page brings the runtime: ONNX Runtime Web 1.31 or later, or LiteRT.js with `createRuntime({ litert })`. The package has two WebAssembly files, and a page loads only the one that the browser supports. `locateFile` of `createRuntime()` says where they are when your bundler does not find them.

[Guide](https://github.com/mybigday/transformers.cpp/blob/main/docs/web.md) · [Tasks and models](https://github.com/mybigday/transformers.cpp#readme) · for Node.js: [@fugood/transformers.node](https://www.npmjs.com/package/@fugood/transformers.node)

Apache-2.0, with the [notices of third parties](THIRD_PARTY_NOTICES.txt). Not affiliated with Hugging Face.
