# Contributing

Bug reports, models that do not work, and pull requests are welcome. For a large change, such as a new task or a new public interface, please open an issue first.

## Reports

What a model does depends on the files, the dtype and the runtime, so please say:

- the model, as a link to its repo, and the dtype
- the runtime with its version (ONNX Runtime or LiteRT), the execution providers, and the platform
- what you expected, for example what `transformers` or transformers.js gives for the same input

For security problems, see [SECURITY.md](SECURITY.md) instead.

## Pull requests

[Development](docs/development.md) says where things are, how to add a model or a task, and how to run the tests.

- **Results**: they should be those of Hugging Face `transformers`. Compare with it, or with transformers.js, and say how you did so. Tests use small graphs or fake ones; do not add real models to the repo.
- **Names**: files and types have the names that `transformers`, `tokenizers` or the Hub use, such as a `model_type`.
- **Weights**: when a model is loaded, only changes of the graph with the same result are allowed. What changes precision belongs in `tfcpp optimize`.
- **Speed**: numeric code goes to `src/math`, with a simple version, versions for x86 and ARM where they help, and a test that compares them.
- **Portability**: the code is C++17 and builds with GCC, Clang, MSVC and Emscripten, with warnings as errors in CI.
- **Documentation**: public headers have `///` comments, from which the API reference is made. Text is in simple English.
- **Dependencies**: they need a permissive license and must be worth their size. Pin them by hash, and run `tools/third_party_notices.py`.

Contributions are under the [Apache License 2.0](LICENSE), as its section 5 says.
