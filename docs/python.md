# Python

The package `transformers-cpp` runs the pipelines without PyTorch. It needs only NumPy, and a runtime. It is not published yet; [Building](#building) says how to install it.

```python
from transformers_cpp import pipeline

transcribe = pipeline("automatic-speech-recognition", "/models/whisper-tiny.gtuf", dtype="q8")
transcribe("/recordings/one.wav", language="en")["text"]

chat = pipeline("text-generation", "/models/SmolLM2-135M-Instruct-ONNX")
messages = [{"role": "user", "content": "What is the capital of France?"}]
chat({"messages": messages, "add_generation_prompt": True}, max_new_tokens=64, on_text=lambda text: print(text, end=""))
```

- A model is a GTUF file or the directory of a repo. The package does not download models.
- A list of inputs gives a list of outputs, and a list of messages is one chat.
- An image is a path, a Pillow image, or a `uint8` array with the shape (height, width) or (height, width, channels). An audio is a path, or `{"data": samples, "sampling_rate": rate}`. Paths can be JPEG, PNG, WAV, MP3 and FLAC files. Where a string can also be text, such as in a chat, use a `pathlib.Path` for a file.
- Options have the names of `transformers`. Outputs have the same form as [in JavaScript](javascript.md), with NumPy arrays for tensors, images and audio.
- `on_text` gets text as it is made, and ends the output early by returning `False`. For a list of inputs it also gets the index of the input. Ctrl+C ends a run of any task.
- `stop=Stop()` lets another thread end the run with `request()`, also while the model reads a long prompt. Tasks that make text return what they have until then, and others raise `Cancelled`.
- Other threads run while a model runs. They can share a pipeline: its calls run one after another.
- A model or a pipeline is freed when nothing refers to it any more. `close()`, or `with`, does it at once.

`Model` reads the files of a model, and `chat_text()` returns the text that the model gets for a chat:

```python
from transformers_cpp import Model

model = Model("/models/SmolLM2-135M-Instruct-ONNX")
model.json("config.json")["model_type"]
model.chat_text({"messages": messages, "add_generation_prompt": True})
generate = pipeline("text-generation", model)
```

## Audio that is still coming

```python
detect = pipeline("voice-activity-detection", "/models/silero-vad")
stream = detect.stream(16000, min_silence_duration=0.5)
for event in stream.push(samples)["events"]:  # an array of any length
    print(event["type"], event["segment"])  # "start", "speech" or "end"
stream.finish()
```

## Voices

```python
speak = pipeline("text-to-audio", "/models/Kokoro-82M-v1.0-ONNX")
speak("Hello there.", voice="af_heart")  # a file in voices/ of the model

# Chatterbox speaks like a recording. Listening to it takes a while, so do that once for a voice that is used again.
speaker = speak.create_speaker("amy.wav")
Path("amy.speaker").write_bytes(speaker)
speak("Hello there.", speaker=speaker)  # or speaker=Path("amy.speaker")
```

A speaker is for the model that made it, in any dtype.

## Keep what was computed

```python
from transformers_cpp import AutoCache

cache = AutoCache()
generate(instructions, cache=cache, max_new_tokens=1)
generate(instructions + question, cache=cache)  # computes only what is new
cache.reused  # how many tokens of that prompt it had
cache.save("instructions.safetensors")  # or, without a path, returns bytes

# later, or in another process
cache = AutoCache.load("instructions.safetensors")  # or the bytes
```

Each chat can have a cache of its own, with any pipeline of the same model. One call at a time can use it. Instead of an `AutoCache` it can be a `DynamicCache` or a `StaticCache(max_cache_len)`: [Caches](text-generation.md#caches) says which models take them, and what is in a file.

## The runtime

The package uses the library of [onnxruntime](https://pypi.org/project/onnxruntime/) 1.31 or later when it is installed, or that of [ai-edge-litert](https://pypi.org/project/ai-edge-litert/) for `runtime="litert"`. A `Runtime` takes another one, and loads execution providers that are libraries of their own:

```python
from transformers_cpp import Runtime

runtime = Runtime("ort", "/opt/onnxruntime/lib/libonnxruntime.so")
runtime.register_provider("QNNExecutionProvider", "libonnxruntime_providers_qnn.so")
classify = pipeline("image-classification", "/models/vit", runtime=runtime, providers=["QNN"])
```

## Building

This needs CMake and a C++17 compiler:

```sh
pip install '.[onnxruntime,test]' # in the directory of the repo
pytest
```

The library loads with `ctypes` and does not depend on the version of Python, so one wheel serves all of them on a platform.
