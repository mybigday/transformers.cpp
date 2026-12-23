"""Writes what the response parser of Hugging Face `transformers` does, for test_response_parser.

Runs its tests, tests/utils/test_chat_parsing.py, and records each parser: the template, the prompt, the parts that it was fed,
the events and the message. The tokenizers of these tests are replaced by small ones.

    python golden.py <checkout of transformers v5.27.1> golden.json
    python golden.py <checkout of transformers v5.27.1> out.json --fuzz 20000   # answers with random changes, not in git
"""

import collections
import copy
import importlib.util
import json
import random
import sys
import unittest
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.utils import get_json_schema
from transformers.utils.chat_parsing import content_parsers, response_parser, response_templates

root, out = Path(sys.argv[1]), Path(sys.argv[2])
fuzz = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.path.insert(0, str(root / "tests" / "utils"))


def small_tokenizer(name, **_):
    if "llama" in name:
        words = ["<unk>", "▁", "▁Hello", "▁there", "▁<", "|", "im", "_", "start", ">", "assistant", "\n"]
        t = Tokenizer(models.Unigram([(w, -float(len(words) - len(w))) for w in words], unk_id=0))
        t.pre_tokenizer = pre_tokenizers.Metaspace(split=False)
        t.decoder = decoders.Metaspace(split=False)
    else:
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        t = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
        t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=t, clean_up_tokenization_spaces=False)


AutoTokenizer.from_pretrained = small_tokenizer

records, contents, bad_templates, tokenizers = [], [], [], []


def is_json(value):
    try:
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
        return True
    except (ValueError, TypeError):
        return False


def index_of(items, item):
    if item not in items:
        items.append(item)
    return items.index(item)


def describe(t):
    config = {"chat_template": t.chat_template, "chat_control_tokens": t.chat_control_tokens}
    return {"tokenizer": json.loads(t.backend_tokenizer.to_str()), "config": {k: v for k, v in config.items() if v}}


load = response_templates.load_response_template


def recorded_load(spec):
    try:
        return load(spec)
    except Exception:
        if is_json(spec):
            index_of(bad_templates, copy.deepcopy(spec))
        raise


class Recorded(response_parser.ResponseParser):
    def __init__(self, response_template, prefix=None, *, tools=None, tokenizer=None):
        self.record = None
        if isinstance(response_template, dict) and prefix is not None:
            schemas = [get_json_schema(t) if callable(t) else t for t in tools] if tools else None
            ids = tokenizer is not None and not isinstance(prefix, str)
            self.record = {
                "template": copy.deepcopy(response_template),
                "prompt": list(map(int, prefix)) if ids else prefix,
                "tools": copy.deepcopy(schemas),
                "steps": [],
            }
            if tokenizer is not None:
                self.record["tokenizer"] = describe(tokenizer)
        try:
            super().__init__(response_template, prefix, tools=tools, tokenizer=tokenizer)
        except Exception:
            self.record = None
            raise
        if self.record is not None:
            self.record["initial"] = copy.deepcopy(self.initial_events)
            records.append(self.record)

    def step(self, part, call):
        entry = {"part": part}
        if self.record is not None:
            self.record["steps"].append(entry)
        try:
            result = call()
        except Exception:
            entry["error"] = True
            raise
        entry["events"] = copy.deepcopy(result if part is not None else result[1])
        if part is None and self.record is not None:
            self.record["message"] = copy.deepcopy(result[0])
        return result

    def feed(self, text):
        if self._finalized or (self._decoder is not None and isinstance(text, str)):
            return super().feed(text)
        return self.step(text if isinstance(text, str) else list(map(int, text)), lambda: super(Recorded, self).feed(text))

    def finalize(self):
        if self._finalized:
            return super().finalize()
        return self.step(None, super().finalize)


def recorded_content(text, name, args):
    entry = {"text": text, "name": name, "args": copy.deepcopy(args)}
    try:
        entry["value"] = copy.deepcopy(parse_content(text, name, args))
        return parse_content(text, name, args)
    except Exception:
        entry["error"] = True
        raise
    finally:
        contents.append(entry)


parse_content = content_parsers.parse_content
upstream = response_parser.ResponseParser
response_parser.load_response_template = recorded_load
response_parser.ResponseParser = Recorded
import transformers.utils.chat_parsing as package  # noqa: E402

package.ResponseParser = Recorded
spec = importlib.util.spec_from_file_location("test_chat_parsing", root / "tests" / "utils" / "test_chat_parsing.py")
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
tests.load_response_template = recorded_load
tests.parse_content = recorded_content


def run_tests():
    names = [n for n in dir(tests) if isinstance(getattr(tests, n), type) and issubclass(getattr(tests, n), unittest.TestCase)]
    suite = unittest.TestSuite()
    for n in names:
        for case in unittest.defaultTestLoader.loadTestsFromTestCase(getattr(tests, n)):
            # These need models from the hub, or torch
            if not any(w in case.id() for w in ("save_load", "tensor", "AutoProcessor")):
                suite.addTest(case)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    print(f"{result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors", file=sys.stderr)


def run_fuzz(count):
    """Answers that are put together from the delimiters and texts of real ones, in random parts."""
    rng = random.Random(1)
    extra = ["\n", " ", "é", "漢字", "🙂", '"', "{", "}", ",", ":", "\\", "<", "|", ">", "1", "true", "</", "<|", "\ufdd0"]
    for _ in range(count):
        name, template, answer = rng.choice(tests._STREAMING_FIXTURES)
        pieces = tests.re.findall(r"<[^<>]*>|[^<>]+|[<>]", answer) + extra
        text = [p for p in tests.re.findall(r"<[^<>]*>|[^<>]+|[<>]", answer)]
        for _ in range(rng.randint(0, 5)):
            at = rng.randint(0, len(text))
            what = rng.random()
            if what < 0.4:
                text.insert(at, rng.choice(pieces))
            elif what < 0.7 and text:
                del text[rng.randrange(len(text))]
            elif text:
                i = rng.randrange(len(text))
                cut = rng.randint(0, len(text[i]))
                text[i] = text[i][:cut] + rng.choice(["", rng.choice(extra)]) + text[i][cut + rng.randint(0, 2) :]
        text = "".join(text)
        cut = rng.choice([0, 0, rng.randint(0, len(text))])
        try:
            parser = Recorded(template, prefix=text[:cut])
            for part in tests._chunk_random(text[cut:], rng):
                parser.feed(part)
            parser.finalize()
        except Exception:
            pass


if fuzz:
    run_fuzz(fuzz)
else:
    run_tests()

# The same answer in many random parts is not needed more than a few times.
seen, kept, templates = collections.Counter(), [], []
for r in records:
    if not r["steps"] or not is_json(r):
        continue
    answer = r["prompt"], [s["part"] for s in r["steps"]]
    key = json.dumps([r["template"], r["tools"], r["prompt"], sum((list(p) for p in answer[1] if p), []), "tokenizer" in r])
    seen[key] += 1
    if seen[key] > (1 if fuzz else 4):
        continue
    r["template"] = index_of(templates, r["template"])
    if "tokenizer" in r:
        r["tokenizer"] = index_of(tokenizers, r["tokenizer"])
    kept.append(r)
contents = [c for c in contents if is_json(c)]
golden = {"templates": templates, "bad_templates": bad_templates, "tokenizers": tokenizers, "contents": contents, "answers": kept}
out.write_text(json.dumps(golden, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"{len(kept)} answers, {len(contents)} contents, {len(bad_templates)} bad templates", file=sys.stderr)
