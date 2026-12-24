# Performance

The defaults are meant to be fast. This page says what they do, and what you can choose. [Benchmarks](benchmarks.md) has the numbers.

| Choice | Where | When |
|---|---|---|
| Files with 4-bit weights | `LoadOptions::dtype = "q4"` | text generation on a CPU |
| Number of threads | `LoadOptions::session.intra_op_threads` | on phones: the number of fast cores. On a Pixel 7 Pro, 2 threads are up to three times as fast as 8 |
| A cache for the chat | `TextGeneration::Options::cache` | chats: a later turn computes only what is new |
| Optimized files | [`tfcpp optimize`](#tfcpp-optimize) | q4 files whose logits still have float weights |
| Exact products | `LoadOptions::session.accuracy_level = 0` | the exact scores matter more than speed |
| The graph as it is | `LoadOptions::session.fuse_operators = false` | to compare with other runtimes |

## Weights in place

Weights are mapped from the repo or the `.gtuf` file, and are not copied where the runtime can use them as they are. On the Web, they are copied into the memory of WebAssembly.

## Changes to the graph

As it loads an ONNX model, the library changes its graph only in ways that compute the same:

- **Attention**: many exports write it out as dozens of nodes, and ONNX Runtime joins them only for CUDA. On the CPU, the library puts `GroupQueryAttention` or `MultiHeadAttention` there. This works for text models such as Qwen2.5, TinyLlama, OLMo, EXAONE, Phi-1.5, StableLM, GPT-2 and Whisper, and for many encoders. Where it can be proven that the mask hides all later tokens, `GroupQueryAttention` is told so (`causal`), and ONNX Runtime uses faster code. The mask stays, for padding.
- **Rotary embeddings**: `RotaryEmbedding`, where the graph turns queries and keys step by step, and it can be proven that the operator does the same.
- **Linear attention**: `LinearAttention` in place of the loop over the tokens in models such as Qwen3.5.
- **Transposed weights**: decoders with a branch for the first step and one for the others, such as Whisper and T5, transpose the token embeddings in each. The library does it once for both, on the CPU, as ONNX Runtime would keep a copy for each.
- **Logits**: only those of the last token of the prompt, where the model returns them for all.

Text models gain the most. Encoders gain little speed, but large ones need less memory. In models with dynamic quantization (`q8`), and with [rounded products](#products-with-rounded-weights), rounding makes any difference in the last bits larger, so some of them can give another answer than without the changes; a tiny change of the input does the same.

## Products with rounded weights

For weights of 4 and 8 bits (`MatMulNBits`), the other side of the products is rounded to 8 bits too, as in llama.cpp. On ARM this makes about four times as many tokens per second. With `accuracy_level = 0` it is not, and the results are those of transformers.js, up to the rounding of floating point. Set it for thresholds on the scores of a decision model, for example, which differ by up to 0.04. A graph that has a level of its own keeps it.

## tfcpp optimize

What also changes the weights is for a tool, once and ahead of time:

```sh
tfcpp optimize Qwen2.5-0.5B-Instruct/ Qwen2.5-0.5B-Instruct-fast/ --dtype q4   # or fast.gtuf
```

Some q4 files still have float weights for the logits, which each new token reads as a whole. This rounds them to 8 bits, and the token embeddings share them where they did so before. Qwen2.5 0.5B, SmolLM2, EXAONE 3.5, OLMo and Whisper have such files; others stay as they are. transformers.js can load the result too.

`--fuse` also writes the attention operators into the graph, which the library otherwise puts there at each load. That is for the CPU only: ONNX Runtime does not have them in this form for WebGPU, for example. In C++, the tool is `optimize()` in [optimize.h](../include/transformers/optimize.h).

## What rounding costs

The change in perplexity over about 4000 tokens of English documentation, and how often the most likely token stays the same:

| q4 model | `accuracy_level` 4 instead of 0 | after `tfcpp optimize` |
|---|---:|---:|
| SmolLM2 135M | +0.1%, 97.7% | +0.2%, 97.7% |
| Qwen2.5 0.5B | not measured | −0.1%, 98.1% |
| LFM2 350M | +0.2%, 98.0% | nothing to change |
| Gemma 3 270M | +1.1%, 96.4% | nothing to change |
