# Text generation

```cpp
auto generate = pipeline<TextGeneration>("gemma-3-270m-it-ONNX", make_ort_backend(), options); // options.dtype = "q4"

TextGeneration::Options o;
o.max_new_tokens = 200;
o.on_token       = [](const TextGeneration::Token & t) { std::cout << t.text << std::flush; return true; }; // false ends it
o.cache          = std::make_shared<AutoCache>(); // the next turn of the chat computes only what is new
auto answer = generate->run(Prompt::chat(R"([{"role": "user", "content": "Hello"}])"), o);
```

The options are those of `GenerationConfig` in `transformers`, with the same meaning and order ([generation.h](../include/transformers/generation.h)); `generation_config.json` of the model gives the defaults. With `num_beams`, it does beam search.

To make it fast, see [Performance](performance.md). To end it from another thread, see [Stopping a run](runtimes.md#stopping-a-run).

## Messages, reasoning and tool calls

For a chat, `message` is the answer as a JSON object, ready to be added to the chat. The reasoning and the calls of tools are apart from the text, whatever the format of the model is:

```cpp
ChatOptions chat;
chat.tools = R"([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])";

o.on_event = [](size_t, const ResponseEvent & e) { // while it is written
    if (e.type == ResponseEvent::Type::chunk && e.field == "content") std::cout << e.text << std::flush;
    return true;
};
auto answer = generate->run(Prompt::chat(messages, chat), o);
// {"role": "assistant", "reasoning_content": "...", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}
std::cout << answer.message;
```

This uses the [response template](https://huggingface.co/docs/transformers/chat_response_parsing) in `tokenizer_config.json`, and those that `transformers serve` has for Qwen and Gemma 4 models without one; `response_template` takes one of your own. For other models, all of the text is `content`. If a call is cut off or is not valid, `message_error` says so, and the rest is still in `message`. `ResponseParser` ([response_parser.h](../include/transformers/response_parser.h)) does the same for text that comes from elsewhere.

## Structured output

Link `transformers::grammar`. The model can then only write what the format allows ([grammar.h](../include/transformers/grammar.h)):

```cpp
#include <transformers/grammar.h>

o.logits_processors = { json_schema(R"({"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]})") };
o.logits_processors = { regex("(yes|no)") };
o.logits_processors = { grammar("root ::= \"yes\" | \"no\" (\" because \" [a-z ]+)?") }; // like the GBNF of llama.cpp
```

There are also Lark grammars, and structural tags for tool calls. For rules of your own, implement a `LogitsProcessor`.

## Caches

The graph itself says what kind of cache the model has. These work, also mixed in one model:

- keys and values that grow with each step (`DynamicCache`)
- GroupQueryAttention, which adds to one block of memory; this is the fastest. On the CPU, the library puts this operator into graphs with the first kind of cache, where it knows the form of their attention
- a fixed length in the graph (`StaticCache`), with `cache_position` or `cache_write_indices`; the text can be as long as the cache
- a fixed length where the graph drops the oldest token, as in models for the Qualcomm NPU
- the state of convolutions and recurrent layers, as in LFM2 and Qwen3.5; it cannot go back to an earlier token, so a cache saves it at up to four places, and goes on from the last one that the new prompt still agrees with

A program chooses how a cache is managed, with one of these classes in the option `cache`. A call throws when the graph does not work with it.

| | |
|---|---|
| `AutoCache` | what fits the graph; works with every model |
| `DynamicCache` | grows with the text; not for a fixed length in the graph |
| `StaticCache` | has all its memory from the start, and ends the text when that is full. For a fixed length in the graph, and with `max_cache_len` for one block of memory, such as that of GroupQueryAttention |

Many exports join the new keys and values to the old ones, which makes a larger tensor at each step, so they need a `DynamicCache`. A `StaticCache` works with them only where the library replaces their attention with GroupQueryAttention at load, as on the CPU. It does not do this with ONNX Runtime Web yet, nor lets graphs write into the memory of the cache there, so a `StaticCache` works there only for a fixed length in the graph. `implementation()` says what an `AutoCache` has become, after its first use.

The type of the numbers is that of the graph: a model whose keys and values are quantized keeps them so in every kind. Models that manage the cache of their decoder themselves, such as Whisper, always take what fits, so those for the Qualcomm NPU need no option.

A model that was exported with GroupQueryAttention, or with such a state, runs only prompts of the same length together; others run one group after another.

### Save a cache to a file

When many prompts begin with the same long text, such as instructions or a document, compute it once and keep it for later runs of the program:

```cpp
o.cache = std::make_shared<AutoCache>();
generate->run(prompt, o);
o.cache->save("manual.safetensors");

// later, or in another process
o.cache = AutoCache::load("manual.safetensors");
generate->run(another_prompt, o); // computes only what comes after the part that is the same
```

- The model must be the same, in the same dtype and for the same backend. Else the first call with the cache throws. The library compares the sizes of the graph and weight files, and samples of them.
- The file is large: 25 to 37 KB for each token with the q4 graphs of four models of 0.3 to 0.8 billion parameters, whose caches are float32.
- `bytes()` returns the file instead, and `load()` also takes a blob, such as `memory_blob()`. The packages for [JavaScript](javascript.md#keep-what-was-computed) and [Python](python.md#keep-what-was-computed) can do both.
- **The file tells what was said**: it has the tokens of the text. On Linux, macOS and Android only its owner can read it.
- Only the cache of one text can be saved, without images, audio or an encoder. With ONNX Runtime, it must be in the memory of the CPU.
- The format is [safetensors](https://huggingface.co/docs/safetensors), so Python can read it. What the tensors mean depends on the graph.

## The tokenizer alone

The parts can be used alone. For example, the tokenizer reads any `tokenizer.json` and the chat template of the model:

```cpp
auto tokenizer = load_tokenizer(*open_model("SmolLM2-135M-Instruct"));
ChatOptions chat;
chat.add_generation_prompt = true;
auto text = tokenizer->apply_chat_template(R"([{"role": "user", "content": "Hello"}])", chat);
EncodeOptions encode;
encode.add_special_tokens = false; // the template has them
auto ids = tokenizer->encode(text, std::nullopt, encode).ids;
```

The headers are [tokenizer.h](../include/transformers/tokenizer.h), [processor.h](../include/transformers/processor.h) and [model.h](../include/transformers/model.h).
