# The GTUF file format, version 1

GTUF (General Transformers Unified Format, `.gtuf`) holds a whole model repo in one file. It is not tied to an inference engine, its contents can be memory-mapped without extraction, and a reader gets the metadata and the file list from the start of the file, usually with one HTTP range request.

> **Status: draft.** The format may still change in ways that older readers do not know, until other projects have tried it. Keep the original repo of a model, so that you can pack it again. Comments are welcome in the [issues](https://github.com/mybigday/transformers.cpp/issues).

It is a community format, not affiliated with Hugging Face or its Transformers library.

## Layout

All integers are little-endian.

| Offset | Size | Contents |
|---:|---:|---|
| 0 | 8 | magic: `89 47 54 55 46 0D 0A 1A` (`\x89GTUF\r\n\x1a`) |
| 8 | 4 | version (u32): 1 |
| 12 | 4 | flags (u32): 0 |
| 16 | 8 | header length in bytes (u64), at most 64 MiB |
| 24 | 8 | size of the whole file (u64), to detect incomplete downloads |
| 32 | header length | header: JSON in UTF-8 |
| next multiple of 16 KiB | | data section |

The contents of each file start at a multiple of 16 KiB, the largest page size in common use. They are never compressed. Padding is zeros. If no file has any contents, the data section may be missing.

## Header

```json
{
  "metadata": {
    "general.architecture": "whisper",
    "general.name": "openai/whisper-tiny",
    "general.formats": ["onnx"]
  },
  "files": {
    "config.json": { "offset": 0, "size": 2243, "sha256": "..." },
    "onnx/encoder_model.onnx": { "offset": 16384, "size": 32904992, "sha256": "..." }
  }
}
```

- `files` (required): every file of the repo by its path.
  - `offset` is relative to the start of the data section, and a multiple of 16384.
  - `size` is in bytes.
  - `sha256` (optional) is the lowercase hexadecimal hash of the contents.
- `metadata` (optional): information for people and tools. Names follow GGUF: `general.architecture` is the `model_type` of `config.json`.
  - `general.formats` (optional) is a list of the formats of the model files, without duplicates. It names formats, not engines, as several engines can run the same format. A file can have more than one, for example the same model for ONNX Runtime and for LiteRT, with one tokenizer. `files` decides: a reader that needs to be sure looks there, also when the key is missing.

    | Format | Files |
    |---|---|
    | `onnx` | `.onnx` |
    | `tflite` | `.tflite` (LiteRT) |

    Writers may add others, in lowercase. Readers must ignore those that they do not know.

Files with the same contents may share one range. Otherwise, ranges must not overlap.

## File names

Names are relative paths separated by `/`. No part may be empty, `.` or `..`. Backslashes, colons and control characters are not allowed. A file cannot be inside another file: `a` and `a/b` cannot both exist.

## Readers

A reader must refuse a file when:

- the magic is wrong, the version is unknown, or any flag is set;
- the file size differs from the one in the preamble;
- the header is too long, is not valid JSON, or has a duplicate key in any object;
- a name, offset, size or overlap breaks the rules above. Check bounds without integer overflow.

A reader must ignore header keys that it does not know. It does not need to check `sha256` when it loads a model, because that reads the whole file.

A later version number means that older readers would misread the file. Optional keys may be added without a new version.
