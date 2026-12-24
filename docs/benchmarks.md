# Benchmarks

How fast the library is, and how much memory it needs, next to others that run the same models. [Performance](performance.md) says what to choose, and what each choice does.

## How it is measured

One script makes all tables, in the same way: [benchmark.py](../tests/manual/benchmark.py). To repeat them on your computer, see the comment in it.

- **Speed** is the median of nine runs: three rounds in which the programs take turns, each time a new process that warms up and then runs three times. Higher is better. The last table has the time of small pieces of work instead, and each round is the median of 60 runs.
- **Memory** is the most that a process had in RAM, with the parts of mapped files that it read.
- **Computer**: AMD Ryzen AI MAX+ 395, Linux, on the CPU with 8 threads. **Phone**: Pixel 7 Pro with 2 threads; it slows down while it is warm, which the median includes.
- **Versions**: 2026-12-24, ONNX Runtime 1.31.1 for this library and for transformers.js 4.3.2-beta.4 in Node.js, llama.cpp 489b7443e, and whisper.cpp 1.9.6, built with its defaults for the computer, and with the dot product and 16-bit float instructions for the phone.

## Text generation

A chat with one message of about 900 to 1000 tokens, then 64 tokens, always the most likely one. The ONNX files are the q4 ones of onnx-community, and llama.cpp has Q4_0 files; both have 4-bit weights, but not the same ones. "Optimized" are the files that [`tfcpp optimize`](performance.md#tfcpp-optimize) makes; "–" means that it changes nothing in this model.

Tokens per second after the prompt:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 164 | 206 | 46.7 | 351 |
| Gemma 3 270M | 219 | – | 71 | 221 |
| LFM2 350M | 184 | – | 96.2 | 274 |
| Qwen2.5 0.5B | 69.4 | 119 | 34.1 | 151 |
| Qwen3.5 0.8B | 63.4 | – | 36.2 | 96.1 |

Tokens of the prompt per second:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 3671 | 3711 | 2651 | 4864 |
| Gemma 3 270M | 5132 | – | 1623 | 5689 |
| LFM2 350M | 2730 | – | 2566 | 3437 |
| Qwen2.5 0.5B | 1850 | 1886 | 1149 | 2203 |
| Qwen3.5 0.8B | 1235 | – | 387 | 1559 |

Peak memory:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 349 MB | 268 MB | 1335 MB | 238 MB |
| Gemma 3 270M | 420 MB | – | 2986 MB | 382 MB |
| LFM2 350M | 456 MB | – | 804 MB | 453 MB |
| Qwen2.5 0.5B | 1395 MB | 684 MB | 3352 MB | 643 MB |
| Qwen3.5 0.8B | 944 MB | – | 3395 MB | 916 MB |

## Text generation on a phone

The same with a message of about 310 to 350 tokens.

| Model | Tokens per second, transformers.cpp | llama.cpp | Of the prompt, transformers.cpp | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 63.8 | 120 | 616 | 685 |
| LFM2 350M | 63.2 | 74.9 | 272 | 379 |

## Speech recognition

A recording of 11 seconds. Rows without "4 bits" have float weights: 32 bits here and in transformers.js, and 16 bits in whisper.cpp, as in its usual files. With 4 bits, whisper.cpp has files that its own tool made (Q4_0). All write the same words, with small differences in punctuation.

Speed as RTFx, the inverse of the real-time factor: seconds of audio that are transcribed in one second.

| Model | transformers.cpp | optimized | transformers.js | whisper.cpp |
|---|---:|---:|---:|---:|
| Whisper tiny | 128 | – | 69.8 | 114 |
| Whisper tiny, 4 bits | 125 | 175 | 68.7 | 156 |
| Whisper base | 67.8 | – | 35 | 58.3 |
| Whisper base, 4 bits | 70.6 | 82 | 37.9 | 88.3 |
| Whisper small | 19.8 | – | 11.1 | 17 |
| Whisper small, 4 bits | 22.5 | 25.2 | 11.5 | 29.1 |
| Moonshine tiny | 213 | – | 116 | – |
| Parakeet CTC 0.6B, 4 bits | 79.7 | – | 72.7 | – |

Peak memory:

| Model | transformers.cpp | optimized | transformers.js | whisper.cpp |
|---|---:|---:|---:|---:|
| Whisper tiny | 338 MB | – | 947 MB | 144 MB |
| Whisper tiny, 4 bits | 281 MB | 164 MB | 891 MB | 96.7 MB |
| Whisper base | 530 MB | – | 1311 MB | 234 MB |
| Whisper base, 4 bits | 379 MB | 244 MB | 1150 MB | 137 MB |
| Whisper small | 1324 MB | – | 2688 MB | 629 MB |
| Whisper small, 4 bits | 651 MB | 502 MB | 1843 MB | 305 MB |
| Moonshine tiny | 232 MB | – | 515 MB | – |
| Parakeet CTC 0.6B, 4 bits | 839 MB | – | 917 MB | – |

## Speech recognition on a phone

The same recording, also as RTFx.

| Model | transformers.cpp | whisper.cpp |
|---|---:|---:|
| Whisper tiny | 18.3 | 7.6 |
| Whisper tiny, 4 bits | 21.7 | 15.8 |
| Whisper base | 8.2 | 3.3 |
| Whisper base, 4 bits | 11 | 8.2 |

## Work around the model

What happens before and after the model, on one thread, next to the usual Python library for it. Milliseconds; lower is better.

| Work | transformers.cpp | Python | Library |
|---|---:|---:|---|
| Encode 11 KB of English, BPE | 0.61 | 1.68 | `tokenizers` |
| Whisper features of 30 s of audio | 0.52 | 4.46 | `transformers` |
| Resize an image, 1920 x 1080 to 224 x 224, bicubic | 1.51 | 7.81 | Pillow |
| Choose 1 of 49152 tokens, with temperature, top_k and top_p | 0.03 | 1.26 | `transformers` with PyTorch |
