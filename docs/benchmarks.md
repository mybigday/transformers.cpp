# Benchmarks

How fast the library is, and how much memory it needs, next to others that run the same models. [Performance](performance.md) says what to choose, and what each choice does.

## How it is measured

One script makes all tables, in the same way: [benchmark.py](../tests/manual/benchmark.py). To repeat them on your computer, see the comment in it.

- **Speed** is the median of nine runs: three rounds in which the programs take turns, each time a new process that warms up and then runs three times. Higher is better. The last table has the time of small pieces of work instead, and each round is the median of 60 runs.
- **Memory** is the most that a process had in RAM, with the parts of mapped files that it read.
- **Computer**: AMD Ryzen AI MAX+ 395, Linux, on the CPU with 8 threads. **Phone**: Pixel 7 Pro with 2 threads; it slows down while it is warm, which the median includes. Its system is GrapheneOS, whose memory allocator is slower than usual. ONNX Runtime allocates much more often than llama.cpp, so the first may be faster on other phones; that was not measured.
- **Versions**: 2026-12-24, ONNX Runtime 1.31.1 for this library and for transformers.js 4.3.2-beta.4 in Node.js, llama.cpp 489b7443e, and whisper.cpp 1.9.6, built with its defaults for the computer, and with the dot product and 16-bit float instructions for the phone.

## Text generation

A chat with one message of about 900 to 1000 tokens, then 64 tokens, always the most likely one. The ONNX files are the q4 ones of onnx-community, and llama.cpp has Q4_0 files; both have 4-bit weights, but not the same ones. "Optimized" are the files that [`tfcpp optimize`](performance.md#tfcpp-optimize) makes; "–" means that it changes nothing in this model.

Tokens per second after the prompt:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 174 | 215 | 44.4 | 363 |
| Gemma 3 270M | 223 | – | 73.4 | 230 |
| LFM2 350M | 219 | – | 101 | 279 |
| Qwen2.5 0.5B | 69.7 | 122 | 34.5 | 145 |
| Qwen3.5 0.8B | 65.8 | – | 36.2 | 102 |

Tokens of the prompt per second:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 4378 | 4246 | 2660 | 5159 |
| Gemma 3 270M | 5256 | – | 1632 | 5453 |
| LFM2 350M | 2675 | – | 2613 | 3521 |
| Qwen2.5 0.5B | 1896 | 1911 | 1157 | 2295 |
| Qwen3.5 0.8B | 1237 | – | 378 | 1496 |

Peak memory:

| Model | transformers.cpp | optimized | transformers.js | llama.cpp |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 346 MB | 260 MB | 1340 MB | 237 MB |
| Gemma 3 270M | 417 MB | – | 2954 MB | 380 MB |
| LFM2 350M | 453 MB | – | 800 MB | 453 MB |
| Qwen2.5 0.5B | 1391 MB | 681 MB | 3315 MB | 642 MB |
| Qwen3.5 0.8B | 939 MB | – | 3406 MB | 916 MB |

## Text generation on a phone

The same with a message of about 310 to 350 tokens.

Tokens per second after the prompt:

| Model | transformers.cpp | optimized | llama.cpp |
|---|---:|---:|---:|
| SmolLM2 135M | 69.5 | 86.5 | 116 |
| LFM2 350M | 60.4 | – | 73.2 |

Tokens of the prompt per second:

| Model | transformers.cpp | optimized | llama.cpp |
|---|---:|---:|---:|
| SmolLM2 135M | 589 | 542 | 686 |
| LFM2 350M | 273 | – | 378 |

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

| Model | transformers.cpp | optimized | whisper.cpp |
|---|---:|---:|---:|
| Whisper tiny | 15.3 | – | 6.7 |
| Whisper tiny, 4 bits | 18.3 | 20.6 | 14.6 |
| Whisper base | 6.3 | – | 2.8 |
| Whisper base, 4 bits | 8.9 | 10.2 | 7.2 |

## Work around the model

What happens before and after the model, on one thread, next to the usual Python library for it. Milliseconds; lower is better.

| Work | transformers.cpp | Python | Library |
|---|---:|---:|---|
| Encode 11 KB of English, BPE | 0.61 | 1.68 | `tokenizers` |
| Whisper features of 30 s of audio | 0.52 | 4.46 | `transformers` |
| Resize an image, 1920 x 1080 to 224 x 224, bicubic | 1.51 | 7.81 | Pillow |
| Choose 1 of 49152 tokens, with temperature, top_k and top_p | 0.03 | 1.26 | `transformers` with PyTorch |
