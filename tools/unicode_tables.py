"""Writes src/utils/unicode_tables.inc by asking Hugging Face `tokenizers` about every character:

    python unicode_tables.py > unicode_tables.inc

It uses Unicode tables of different ages, some of them old. With newer ones, a text with newer characters
would get other tokens than the model was trained with.
"""
import sys
import unicodedata
from tokenizers import normalizers as N, pre_tokenizers as P

characters = [chr(c) for c in range(sys.maxunicode + 1) if not 0xD800 <= c < 0xE000]
bert = dict(clean_text=False, handle_chinese_chars=False, strip_accents=False, lowercase=False)


def removed_by(normalizer):
    return lambda c: normalizer.normalize_str("a" + c + "b") == "ab"


def punctuation(c):
    if c < "\x80":
        return unicodedata.category(c)[0] == "P"
    return [piece for piece, _ in split.pre_tokenize_str("a" + c + "b")] == ["a", c, "b"]


def unnormalized(c):
    """None when a newer table would not change the character either."""
    if 0xAC00 <= ord(c) < 0xD7A4:  # Hangul, which unicodedata.decomposition() leaves out
        return False
    if unicodedata.category(c) != "Cn" and not unicodedata.decomposition(c) and not unicodedata.combining(c):
        return None
    marks = "a\u0301" + c + "\u0323"
    return nfkd.normalize_str(c) == c and nfkd.normalize_str(marks) == marks


split, nfkd = P.BertPreTokenizer(), N.NFKD()
tables = dict(
    kPunctuation=punctuation,
    kMarks=removed_by(N.StripAccents()),
    kNonspacingMarks=removed_by(N.BertNormalizer(**dict(bert, strip_accents=True))),
    kControl=removed_by(N.BertNormalizer(**dict(bert, clean_text=True))),
    kUnnormalized=unnormalized,
)
for name, test in tables.items():
    bounds, inside = [], False
    for c in characters:
        now = test(c)
        if now is not None and now != inside:
            bounds.append(ord(c))
            inside = now
    print(f"constexpr uint32_t {name}[] = {{")
    for i in range(0, len(bounds), 12):
        print("    " + " ".join(f"0x{b:x}," for b in bounds[i:i + 12]))
    print("};")
