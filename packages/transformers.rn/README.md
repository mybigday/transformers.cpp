# transformers.rn

Runs the models of [transformers.js](https://github.com/huggingface/transformers.js) natively in React Native, on Android, iOS and tvOS. It is the package of [transformers.cpp](https://github.com/mybigday/transformers.cpp) for them.

```sh
npm install transformers.rn
```

```js
import { createRuntime } from 'transformers.rn'

const runtime = await createRuntime()
const model = await runtime.open(path) // the directory of a repo, or a .gtuf file
const transcribe = await model.pipeline('automatic-speech-recognition', { dtype: 'q8' })
const { text } = await transcribe({ $file: recording }, { language: 'en' })
```

**Android** compiles the library with the app, which needs the NDK and CMake, and downloads the sources of PCRE2 and utf8proc from GitHub. ONNX Runtime comes from Maven; `transformersCpp.onnxruntime` in `gradle.properties` names another package, or `none`.

**iOS and tvOS** need version 15.1 or later, and the pod `onnxruntime-c` 1.31 or later. CocoaPods has only 1.30 so far, so name another source in the Podfile of the app:

```ruby
pod 'onnxruntime-c', :git => 'https://github.com/mybigday/bricks-onnxruntime-ios.git', :tag => 'v1.31.1'
```

It has native code, so it does not run in Expo Go.

[Guide](https://github.com/mybigday/transformers.cpp/blob/main/docs/javascript.md) · [Tasks and models](https://github.com/mybigday/transformers.cpp#readme)

Apache-2.0, with the [notices of third parties](THIRD_PARTY_NOTICES.txt). Not affiliated with Hugging Face.
