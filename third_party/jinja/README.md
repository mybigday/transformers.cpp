The Jinja engine of [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit
`ee4671584cbb7da8a281e7ee846c61083fb63f58`: `common/jinja` without `caps`, and `json` and `unicode` of
`common`, which it needs. `ggml.h` and `CMakeLists.txt` are ours, and there are changes in
`jinja/runtime.{h,cpp}` and `jinja/value.{h,cpp}`, marked `transformers.cpp:`, so that results are those of Python:

- None is printed, and joined with `~`, as "None"
- `{{ x }}` prints a list or a dict
- `in` takes an undefined value on its left
- strings are made of characters and not of bytes, in loops, indices, slices and `length`
- filters of lists take strings

With them, the chat templates of 530 popular models of the Hub (206 different ones, with 8 chats each) give the same
text as `transformers`. One known difference: `|safe` does not make later parts of an expression HTML-escaped.

Other engines were compared in December 2026. Jinja2Cpp (its unreleased 2.0) gave the same text for all, but adds about
3.6 MB to a program instead of 0.45 MB. minja and jinja.cpp failed on many of the templates.

To update, copy the files again and repeat the changes. The build renames everything that they export, so that an application
can link llama.cpp as well. Look for new global names with `nm`.
