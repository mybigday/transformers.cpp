"""Writes reference results of Hugging Face `tokenizers` for test_tokenizer:

    python golden.py                             small tokenizers of every kind, trained here
    python golden.py out.json tokenizer.json...  existing tokenizers
"""
import json
import os
import sys
from random import Random
from tokenizers import (AddedToken, Regex, Tokenizer, decoders as D, models as M, normalizers as N,
                        pre_tokenizers as P, processors as X, trainers as T)

TEXTS = [
    "new⹉ marks⹕ ㋿ \u0561\u0588 a\u08d3\u0301\u0323b a\u1df6\u0323 x᙭y ",  # classes changed in newer versions of Unicode
    "", " ", "Hello, world!", "  leading and   multiple  spaces  ", "I'm sure they'll say we've won; don't you?",
    "naïve café résumé ÅÇ İstanbul ẞ ﬁne ① ｆｕｌｌ", "今天天氣很好,我們去公園散步吧。", "東京で寿司を食べました 안녕하세요",
    "3.14159 + 2024-12-22 = 0x1F ½ Ⅷ", "line one\nline two\r\n\ttabbed\u00a0nbsp\u3000wide", "emoji 👍🏽 👨‍👩‍👧 🇹🇼 done",
    "<s>special</s> [CLS] inside [MASK] text <|endoftext|>after", "e\u0301 combining \u0e01\u0e33 \u0928\u093f",
    "supercalifragilisticexpialidocious " * 3, "zero\u200bwidth \ufeffbom \x07bell \ufffd", "ünïcödé MiXeD CaSe ΑΒΓ АБВ",
    "https://example.com/path?q=1&r=two#frag", "def f(x):\n    return x  # comment\n\n\n", "...!!!???", "a" * 120,
    "x|.|?|!|,|' |n't|'m|do not|'s|'ve|'re|y",  # each rule of the cleanup of WordPiece
]
PAIRS = [("How are you?", "I am fine."), ("", "b"), ("今天", "tomorrow")]


# What test_tokenizer passes for each entry of "cuts": max_length, stride, strategy, direction.
CUTS = [(12, 0, "longest_first", "right"), (9, 2, "longest_first", "right"), (9, 1, "longest_first", "left"),
        (10, 1, "only_first", "right"), (11, 0, "only_second", "left")]


def flat(offsets):
    return [i for pair in offsets for i in pair]


def details(e):
    return dict(ids=e.ids, type_ids=e.type_ids, tokens=e.tokens, offsets=flat(e.offsets), words=none_to(e.word_ids), sequences=none_to(e.sequence_ids),
                special=e.special_tokens_mask)


def cut(tok, text, pair):
    out = []
    for length, stride, strategy, direction in CUTS:
        tok.enable_truncation(length, stride=stride, strategy=strategy, direction=direction)
        try:
            e = tok.encode(text, pair)
            # Without sequence_ids: the original loses those of overflowing parts when there is no post-processor.
            out.append([[p.ids, flat(p.offsets)] for p in [e] + e.overflowing])
        except BaseException:  # a panic is not an Exception
            out.append(None)  # the text is too short, or there is no pair
    tok.no_truncation()
    return out


def none_to(ids):
    return [-1 if i is None else i for i in ids]


def cases(tok):
    out = []
    for text, pair in [(t, None) for t in TEXTS] + PAIRS:
        e = tok.encode(text, pair)
        case = dict(text=text, pair=pair, **details(e), cuts=cut(tok, text, pair), plain=details(tok.encode(text, pair, add_special_tokens=False))["ids"],
                    plain_types=tok.encode(text, pair, add_special_tokens=False).type_ids,
                    decoded=tok.decode(e.ids), decoded_all=tok.decode(e.ids, skip_special_tokens=False))
        words = tok.encode(text.split(" "), None if pair is None else pair.split(" "), is_pretokenized=True)
        case["split"] = dict(ids=words.ids, offsets=flat(words.offsets), words=none_to(words.word_ids))
        tok.encode_special_tokens = True
        case["no_special"] = tok.encode(text, pair).ids
        tok.encode_special_tokens = False
        stream = D.DecodeStream(skip_special_tokens=False)
        try:
            case["stream"] = [stream.step(tok, i) or "" for i in e.ids]
        except BaseException:  # a panic is not an Exception
            case["stream"] = None  # a decoder that changes what it has already said
        out.append(case)
    return out


def loose(tok):
    """Ids in an order that no text gives."""
    random = Random(1)
    out = []
    for _ in range(40):
        ids = [random.randrange(tok.get_vocab_size()) for _ in range(random.randrange(1, 12))]
        try:
            out.append([ids, tok.decode(ids, skip_special_tokens=False)])
        except BaseException:
            pass
    return out


def build(name, model, trainer, normalizer=None, pre=None, post=None, decoder=None, added=()):
    tok = Tokenizer(model)
    if normalizer: tok.normalizer = normalizer
    if pre: tok.pre_tokenizer = pre
    tok.train_from_iterator([t for t in TEXTS if "supercali" not in t] * 4, trainer)
    tok.add_tokens(list(added))
    if post: tok.post_processor = post(tok)
    if decoder: tok.decoder = decoder
    data = json.loads(tok.to_str())
    tok = Tokenizer.from_str(json.dumps(data))
    return dict(name=name, tokenizer=data, cases=cases(tok), loose=loose(tok))


def bert(tok):
    ids = [(t, tok.token_to_id(t)) for t in ("[CLS]", "[SEP]")]
    return X.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=ids)


def roberta(tok):
    return X.RobertaProcessing(("</s>", tok.token_to_id("</s>")), ("<s>", tok.token_to_id("<s>")))


def small():
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<s>", "</s>", "<|endoftext|>"]
    bytes_ = [f"<0x{i:02X}>" for i in range(256)]
    added = [AddedToken("sure", single_word=True, normalized=True), AddedToken("[EXTRA]", lstrip=True, rstrip=True), AddedToken("one\nline", normalized=False),
             AddedToken("supercali"), AddedToken("supercalifragil"), AddedToken("super")]
    quiet = dict(show_progress=False, special_tokens=special)
    split = Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    yield build("wordpiece-bert", M.WordPiece(unk_token="[UNK]"), T.WordPieceTrainer(vocab_size=700, **quiet),
                N.BertNormalizer(), P.BertPreTokenizer(), bert, D.WordPiece(), added)
    yield build("wordpiece-cased", M.WordPiece(unk_token="[UNK]", max_input_chars_per_word=20), T.WordPieceTrainer(vocab_size=700, **quiet),
                N.BertNormalizer(lowercase=False, strip_accents=False), P.Sequence([P.WhitespaceSplit(), P.Punctuation("merged_with_previous")]), bert, D.WordPiece(cleanup=False))
    yield build("bpe-gpt2", M.BPE(), T.BpeTrainer(vocab_size=900, initial_alphabet=P.ByteLevel.alphabet(), **quiet),
                None, P.ByteLevel(add_prefix_space=True), roberta, D.ByteLevel(), added)
    yield build("bpe-split", M.BPE(ignore_merges=True), T.BpeTrainer(vocab_size=900, initial_alphabet=P.ByteLevel.alphabet(), **quiet),
                N.NFC(), P.Sequence([P.Split(split, "isolated"), P.Digits(True), P.ByteLevel(add_prefix_space=False, use_regex=False)]), None, D.ByteLevel())
    yield build("bpe-byte-fallback", M.BPE(unk_token="[UNK]", fuse_unk=True, byte_fallback=True),
                T.BpeTrainer(vocab_size=900, show_progress=False, special_tokens=special + bytes_, limit_alphabet=60),
                N.Sequence([N.Prepend("▁"), N.Replace(" ", "▁")]), None, None,
                D.Sequence([D.Replace("▁", " "), D.ByteFallback(), D.Fuse(), D.Strip(" ", 1, 0)]))
    yield build("bpe-suffix", M.BPE(unk_token="[UNK]", end_of_word_suffix="</w>", fuse_unk=True),
                T.BpeTrainer(vocab_size=700, end_of_word_suffix="</w>", limit_alphabet=60, **quiet),
                N.Sequence([N.NFKD(), N.StripAccents(), N.Lowercase()]), P.Whitespace(), None, D.BPEDecoder())
    for scheme, split_ in ("always", True), ("first", False), ("never", True):
        yield build(f"unigram-{scheme}", M.Unigram(), T.UnigramTrainer(vocab_size=400, unk_token="[UNK]", **quiet),
                    N.Sequence([N.NFKC(), N.Strip(), N.Replace(Regex(" {2,}"), " ")]),
                    P.Metaspace(prepend_scheme=scheme, split=split_), roberta, D.Metaspace(prepend_scheme=scheme, split=split_), added)
    yield build("wordpiece-cleanup", M.WordLevel(unk_token="[UNK]"), T.WordLevelTrainer(**quiet), None, P.CharDelimiterSplit("|"), None, D.WordPiece())
    yield build("bpe-byte-normalizer", M.BPE(), T.BpeTrainer(vocab_size=600, initial_alphabet=P.ByteLevel.alphabet(), **quiet),
                N.Sequence([N.NFKC(), N.Lowercase(), N.ByteLevel()]), P.Split(Regex("Ġ"), "merged_with_next"), lambda tok: X.ByteLevel(trim_offsets=True), D.ByteLevel(), added)
    yield build("bpe-dropout-all", M.BPE(unk_token="[UNK]", dropout=1.0), T.BpeTrainer(vocab_size=700, **quiet), N.Nmt(), P.UnicodeScripts(), None, D.Fuse())
    yield build("bpe-dropout-none", M.BPE(unk_token="[UNK]", dropout=0.0), T.BpeTrainer(vocab_size=700, **quiet), N.Nmt(),
                P.Sequence([P.UnicodeScripts(), P.FixedLength(4)]), None, D.Fuse())
    yield build("bpe-llama", M.BPE(), T.BpeTrainer(vocab_size=600, initial_alphabet=P.ByteLevel.alphabet(), **quiet), None, P.ByteLevel(add_prefix_space=False),
                lambda tok: X.Sequence([X.ByteLevel(trim_offsets=True, add_prefix_space=False), bert(tok)]), D.ByteLevel(), added)
    yield build("wordlevel", M.WordLevel(unk_token="[UNK]"), T.WordLevelTrainer(**quiet), N.NFD(), P.CharDelimiterSplit(" "), None, D.CTC(pad_token="[PAD]"))


if len(sys.argv) > 2:
    sets = []
    for path in sys.argv[2:]:
        tok = Tokenizer.from_file(path)
        tok.no_truncation()
        tok.no_padding()
        sets.append(dict(name=path, path=os.path.abspath(path), cases=cases(tok), loose=loose(tok)))
    out = sys.argv[1]
else:
    sets = list(small())
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(sets, f, ensure_ascii=True, separators=(",", ":"))
