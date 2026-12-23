"""Writes THIRD_PARTY_NOTICES.txt: the licenses of all code that can become part of a build.

    cmake -B build && python tools/third_party_notices.py build

The build directory has the code that CMake downloads. Run it again when a dependency changes.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""
APACHE = "Apache License 2.0: the text is that of the file LICENSE of transformers.cpp."


def main():
    deps = pathlib.Path(sys.argv[1]) / "_deps"
    here = ROOT / "third_party"

    def text(path):
        found = path.read_text(encoding="utf-8").strip()
        return APACHE if re.match(r"\s*Apache License\s+Version 2\.0", found) else found

    def comment(path):  # the first comment of a header
        return re.sub(r"(?m)^ \* ?", "", re.search(r"/\*(.*?)\*/", path.read_text(encoding="utf-8"), re.S)[1]).strip()

    def all_of(directory):
        return "\n\n".join(f"--- {p.name} ---\n{text(p)}" for p in sorted(directory.iterdir()))

    phonemis, verbalis, xgrammar = deps / "phonemis-src", deps / "verbalis-src", deps / "xgrammar-src"
    parts = [
        ("In every build", [
            ("nlohmann/json", "https://github.com/nlohmann/json", "Copyright (c) 2013-2025 Niels Lohmann\n\n" + MIT),
            ("sha256", "https://github.com/jb55/sha256.c", text(here / "sha256/LICENSE")),
            ("rotate-bits", "https://github.com/jb55/rotate-bits.h", text(here / "rotate-bits/LICENSE.md")),
        ]),
        ("With TFCPP_BACKEND_ORT or TFCPP_BACKEND_LITERT (headers; the runtimes themselves are not part of the build)", [
            ("ONNX Runtime", "https://github.com/microsoft/onnxruntime", text(here / "onnxruntime/LICENSE")),
            ("LiteRT", "https://github.com/google-ai-edge/LiteRT", text(here / "litert/LICENSE")),
        ]),
        ("With TFCPP_PIPELINES", [
            ("PCRE2", "https://github.com/PCRE2Project/pcre2", text(deps / "pcre2-src/LICENCE.md")),
            ("sljit, in PCRE2", "https://github.com/zherczeg/sljit", comment(deps / "pcre2-src/deps/sljit/LICENSE")),
            ("utf8proc", "https://github.com/JuliaStrings/utf8proc", text(deps / "utf8proc-src/LICENSE.md")),
            ("The chat template engine of llama.cpp", "https://github.com/ggml-org/llama.cpp", text(here / "jinja/LICENSE")),
            ("Hugging Face transformers, transformers.js and tokenizers", "https://github.com/huggingface",
             "Copyright The HuggingFace Team. All rights reserved.\nSome prompts and tables are theirs, and much of this library does what they do.\n\n" + APACHE),
            ("open-jev", "https://github.com/nico-martin/open-jev", text(here / "open-jev/LICENSE")),
        ]),
        ("With TFCPP_GRAMMAR", [
            ("XGrammar", "https://github.com/mlc-ai/xgrammar", text(xgrammar / "NOTICE") + "\n\n" + text(xgrammar / "LICENSE")),
            ("picojson, in XGrammar", "https://github.com/kazuho/picojson", comment(xgrammar / "3rdparty/picojson/picojson.h")),
            ("DLPack", "https://github.com/dmlc/dlpack", text(here / "dlpack/LICENSE")),
        ]),
        ("With TFCPP_PHONEMIS (its data is not part of the build)", [
            ("Phonemis", "https://github.com/software-mansion-labs/Phonemis", text(phonemis / "LICENSE") + "\n\n" + all_of(phonemis / "licenses")),
            ("Verbalis", "https://github.com/software-mansion-labs/Verbalis", text(verbalis / "LICENSE") + "\n\n" + all_of(verbalis / "licenses")),
        ]),
        ("With TFCPP_PINYIN (its dictionaries, CC BY-SA, are not part of the build)", [
            ("cpp-pinyin", "https://github.com/wolfgitpr/cpp-pinyin", text(deps / "cpp_pinyin-src/LICENSE")),
        ]),
        ("With TFCPP_SERVER, in the program tfcpp", [
            ("cpp-httplib", "https://github.com/yhirose/cpp-httplib", text(deps / "cpp_httplib-src/LICENSE")),
            ("stb_image", "https://github.com/nothings/stb", text(deps / "stb-src/LICENSE")),
            ("dr_libs", "https://github.com/mackron/dr_libs", text(deps / "dr_libs-src/LICENSE")),
        ]),
    ]
    out = ["Third-party notices of transformers.cpp", "", "transformers.cpp is under the Apache License 2.0 (see LICENSE). It contains or can be built with the code below.",
           "Keep this file with programs that you distribute. It is written by tools/third_party_notices.py.", ""]
    for title, entries in parts:
        out += ["=" * 100, title, "=" * 100, ""]
        for name, url, license_text in entries:
            out += [f"{name}\n{url}", "-" * 100, license_text, "", ""]
    (ROOT / "THIRD_PARTY_NOTICES.txt").write_text("\n".join(line.rstrip() for line in "\n".join(out).split("\n")).rstrip() + "\n", encoding="utf-8")


main()
