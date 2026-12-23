"""Writes src/tokenizer/pre_tokenizers/unicode_scripts.inc from the table of Hugging Face `tokenizers`:

    python unicode_scripts.py tokenizers/src/pre_tokenizers/unicode_scripts/scripts.rs > unicode_scripts.inc

Their table and not a newer one, because a script that changes would change the tokens of a model.
"""
import re
import sys

source = open(sys.argv[1], encoding="utf-8").read().split("mod tests")[0]
runs = [(int(a, 16), int(b or a, 16), name)
        for a, b, name in re.findall(r"(0x[0-9A-Fa-f]+)(?:\s*\.\.=\s*(0x[0-9A-Fa-f]+))?\s*=>\s*Script::(\w+)", source)]
# As fixed_script() there does.
exceptions = {0x20: "Any", 0x30FC: "Han"}
same = {"Hiragana": "Han", "Katakana": "Han"}

parts = []
for first, last, name in runs:
    for c in sorted(e for e in exceptions if first <= e <= last):
        parts += [(first, c - 1, name), (c, c, exceptions[c])]
        first = c + 1
    parts.append((first, last, name))

numbers, out, end, current = {"Any": 0}, [], 0, 0
for first, last, name in sorted(p for p in parts if p[0] <= p[1]):
    number = numbers.setdefault(same.get(name, name), len(numbers))
    if first > end and current:
        out.append(end << 8)
        current = 0
    if number != current:
        out.append(first << 8 | number)
        current = number
    end = last + 1
out.append(end << 8)
assert out == sorted(out) and len(numbers) < 256
for i in range(0, len(out), 12):
    print(" ".join(f"0x{n:x}," for n in out[i:i + 12]))
