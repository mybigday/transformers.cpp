# Benchmarks

How fast the library is, and how much memory it needs, next to others that run the same models. [Performance](performance.md) says what to choose, and what each choice does.

## How it is measured

One script makes all tables, in the same way: [benchmark.py](../tests/manual/benchmark.py). To repeat them on your computer, see the comment in it.

- **Speed** is the median of nine runs: three rounds in which the programs take turns, each time a new process that warms up and then runs three times. Higher is better. The last table has the time of small pieces of work instead, and each round is the median of 60 runs.
- **Memory** is the most that a process had in RAM, with the parts of mapped files that it read.
- **Computer**: AMD Ryzen AI MAX+ 395, Linux, on the CPU with 8 threads. **Phone**: Pixel 7 Pro with 2 threads; it slows down while it is warm, which the median includes.
- **Versions**: 2026-12-23, ONNX Runtime 1.31.1 for this library and for transformers.js 4.3.2-beta.4 in Node.js, llama.cpp 489b7443e.

## Text generation

A chat with one message of about 900 to 1000 tokens, then 64 tokens, always the most likely one. The ONNX files are the q4 ones of onnx-community, and llama.cpp has Q4_0 files; both have 4-bit weights, but not the same ones. "Optimized" are the files that [`tfcpp optimize`](performance.md#tfcpp-optimize) makes; "–" means that it changes nothing in this model.

Tokens per second after the prompt:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 164 | 205 | 46.9 | 352 |
| Gemma 3 270M | 214 | – | 74 | 209 |
| LFM2 350M | 196 | – | 98 | 264 |
| Qwen2.5 0.5B | 71.9 | 114 | 34.7 | 154 |
| Qwen3.5 0.8B | 66.2 | – | 37.1 | 97.7 |

Tokens of the prompt per second:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 3794 | 3796 | 2693 | 5269 |
| Gemma 3 270M | 5387 | – | 1643 | 5773 |
| LFM2 350M | 2579 | – | 2559 | 3557 |
| Qwen2.5 0.5B | 1860 | 1900 | 1140 | 2162 |
| Qwen3.5 0.8B | 1208 | – | 426 | 1460 |

Peak memory:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 384 MB | 314 MB | 1344 MB | 237 MB |
| Gemma 3 270M | 423 MB | – | 3088 MB | 382 MB |
| LFM2 350M | 563 MB | – | 808 MB | 453 MB |
| Qwen2.5 0.5B | 1397 MB | 688 MB | 3328 MB | 644 MB |
| Qwen3.5 0.8B | 999 MB | – | 3396 MB | 916 MB |

## Text generation on a phone

The same with a message of about 310 to 350 tokens.

| Model | Tokens per second, transformers.cpp | llama.cpp | Of the prompt, transformers.cpp | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 56.5 | 101 | 504 | 591 |
| LFM2 350M | 54.5 | 59.2 | 228 | 307 |

## Speech recognition

Seconds of audio that are transcribed in one second, for a recording of 11 seconds, and peak memory. Whisper and Moonshine have float weights, and Parakeet 4-bit ones.

| Model | Speed, transformers.cpp | transformers.js | Memory, transformers.cpp | transformers.js |
|---|---:|---:|---:|---:|
| Whisper tiny | 133 | 69.7 | 421 MB | 952 MB |
| Moonshine tiny | 240 | 117 | 270 MB | 528 MB |
| Parakeet CTC 0.6B | 78.4 | 73.8 | 908 MB | 924 MB |

## Work around the model

What happens before and after the model, on one thread, next to the usual Python library for it. Milliseconds; lower is better.

| Work | transformers.cpp | Python | Library |
|---|---:|---:|---|
| Encode 11 KB of English, BPE | 0.60 | 1.62 | `tokenizers` |
| Whisper features of 30 s of audio | 0.54 | 4.48 | `transformers` |
| Resize an image, 1920 x 1080 to 224 x 224, bicubic | 1.78 | 7.77 | Pillow |
| Choose 1 of 49152 tokens, with temperature, top_k and top_p | 0.03 | 1.26 | `transformers` with PyTorch |
