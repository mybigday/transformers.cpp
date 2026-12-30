# HTTP server

`tfcpp serve` runs models behind the HTTP API of OpenAI, as `transformers serve` does, so that programs made for that API can use them:

```sh
tfcpp serve Qwen3-0.6B-ONNX/ embed=all-MiniLM-L6-v2.gtuf --dtype q4
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
answer = client.chat.completions.create(model="Qwen3-0.6B-ONNX", messages=[{"role": "user", "content": "Hello"}])
```

Models are directories, `.gtuf` or `.litertlm` files on this computer; nothing is downloaded. A model has the name of its file, or the one before `=`. A request without `model` goes to the first one. The [runtime](runtimes.md) is LiteRT for models that have only its files, and else ONNX Runtime; `--ort-library` and `--litert-library` say where it is. `tfcpp` without arguments lists all options.

## Endpoints

| Endpoint | Needs a model for | |
|---|---|---|
| `POST /v1/chat/completions` | text generation, or images or audio to text | streaming, tools, reasoning, `response_format`, `image_url`, `input_audio` |
| `POST /v1/responses`, `GET` and `DELETE /v1/responses/{id}` | the same | the newer form of chats, with `previous_response_id` |
| `POST /v1/completions` | text generation | text without a chat template |
| `POST /v1/embeddings` | feature extraction | of unit length; `dimensions` shortens them |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | speech recognition | text, JSON with times of segments or words, SRT, WebVTT, streaming |
| `POST /v1/audio/speech` | text to audio | WAV, or raw PCM as it is made |
| `POST /v1/systemone` | [decision](../README.md#supported-tasks) | typed questions, in the format of the System One API |
| `GET /v1/models`, `GET /health` | | |

What differs from OpenAI:

- **Sampling**: what a request does not set comes from `generation_config.json` of the model. `top_k`, `min_p` and `repetition_penalty` work too. An answer has at most `--max-tokens` tokens (2048) unless the request sets a limit.
- **Reasoning** is in `reasoning_content`. `chat_template_kwargs`, such as `{"enable_thinking": false}`, goes to the chat template.
- **`response_format`** turns thinking off where the template knows `enable_thinking`, because the format is that of all the text.
- **Tools**: `tool_choice` can be `auto` or `none`. In a stream, each call comes in one piece.
- **Embeddings** are pooled as `1_Pooling/config.json` says, or else by the mean. Many repos lack that file, so give `--pooling cls` or `last` when the model needs it.
- **Images** are JPEG or PNG, and **audio** is WAV, MP3 or FLAC. They must be in the request, as `data:` URLs or base64: the server does not fetch addresses. A request can have 32 MB.
- **Speech** comes as WAV when the request does not name a format. `mp3` and other compressed formats are an error, so clients that ask for one by default need `response_format` `wav` or `pcm`.
- **Not supported**: `n` over 1, `logprobs`, the `prompt` of transcriptions, the `instructions` for speech. They are an error, not ignored.

## Responses

`/v1/responses` does the same as chat completions, with other names. Reasoning is an item of type `reasoning` with its text in `content`.

The server remembers the last 1000 responses, or 64 MB of them, for `previous_response_id`. They are in memory only and gone when it stops. Everyone with the key can read a response if they know its id. `"store": false` keeps nothing; then send the items of the answer back in `input`.

Only tools of type `function` work, so there is no web or file search. `background`, `conversation` and `truncation: "auto"` are not supported.

## Voices

`voice` is the name of a file in `voices/` of the repo, such as `af_heart` for Kokoro, or in the directory of `--voices`: numbers (`.bin`), a recording to speak like (`.wav`, for Chatterbox and Pocket TTS), what was [made of one](speech.md#voices) (`.speaker`, or `.safetensors` as transformers has them for Pocket TTS), or a speaker file of OuteTTS (`.json`). `default` is `default_voice.wav` of the repo. Models with one voice take any name.

Some models read phonemes or pinyin and not letters. Name the data for that after the model:

```sh
tfcpp serve Kokoro-82M-v1.0-ONNX --phonemis en-us=Phonemis/data/en-us --phonemis fr=Phonemis/data/fr
tfcpp serve Bert-VITS2 --pinyin cpp-pinyin/data/dialects/mandarin --phonemis en-us=Phonemis/data/en-us
tfcpp serve OuteTTS-0.2-500M --part codec=WavTokenizer-large-speech-75token_decode
```

`--part` is not needed when OuteTTS [has its codec](speech.md#text-to-speech-and-music) in its own directory or file.

With several languages, the first letter of a Kokoro voice chooses one, or `language` in the request does. The data of Phonemis is in Git LFS, so clone its repo; an archive from GitHub does not have it. Bert-VITS2 needs pinyin, and `--phonemis` only for English words in Chinese. A long text is spoken in parts of a few sentences.

## Many requests

Each model answers one request at a time; others wait in line, up to 64. This fits one device or a few users, not a public service. The server ends an answer when its client leaves.

It keeps the caches of the last chats (`--cached-chats`, 2), so that the next turn need not read the whole chat again. Each takes memory for as long as the server runs. `usage.prompt_tokens_details.cached_tokens` says how much was saved.

With `--cache-dir <dir>`, the server writes these caches to files when it ends by Ctrl+C or SIGTERM, and goes on with them the next time. This also helps when all chats begin with the same long instructions. The files are large, 25 MB or more for each 1000 tokens even with small models, and contain the text of the chats; only their owner can read them, except on Windows. Chats with images or audio are not saved, nor are caches in the memory of an accelerator with ONNX Runtime. Use a directory for one server at a time. If the model has changed, the server says so and reads the chat again.

## Access

The server listens on `localhost` only, and without a key it refuses requests that were sent to another host name. With `--host 0.0.0.0` others can reach it: give it a key with `TFCPP_API_KEY` or `--api-key` (other users of the computer can see the arguments of a program). It has no TLS, so put a proxy in front of it on a network that you do not trust. Web pages can use it only with `--cors <origin>`.

## Building it

It is a part of the `tfcpp` tool, and not of the library, which has no network code. `-DTFCPP_SERVER=OFF` leaves it out. `tests/manual/serve_openai.py` tests a running server, also with images and audio, with the Python SDK of OpenAI.
