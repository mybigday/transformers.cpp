# Security

## Reporting a problem

Please do not open a public issue. Use **Report a vulnerability** on the [Security page](https://github.com/mybigday/transformers.cpp/security) of the repo, which only the maintainers can read. Say which version or commit it is, and add a file or a request that shows the problem if you can.

The project is young: only the latest commit on `main` gets fixes.

## What counts

- **Model files from others**: a repo directory, `.gtuf`, `.litertlm`, tokenizer, chat template or saved cache that makes this library read or write out of bounds, open files outside of the model, or run code.
- **Media and requests** that do so in `tfcpp serve`, or that get past its API key or its checks of the host and origin.
- **Web pages** that can use a server on the computer of their visitor without `--cors`.

## What does not

- A graph is a program for the runtime. It can use much time or memory, and problems in ONNX Runtime or LiteRT themselves belong to those projects. Custom operator libraries and execution providers are native code: load only those that you trust.
- `tfcpp serve` has no TLS, no users and no rate limits. It is made for one computer or a network that you trust; see [Access](docs/serve.md#access).
- What a model writes. Check it before you use it, in particular calls of tools.
- `.gtuf` files have hashes against damage, not a signature. They do not say who made a file.
