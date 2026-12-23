"""Writes what the logits processors and warpers of transformers do, for test_generation.cpp:

    python golden.py golden.json              the fixture
    python golden.py <file> <vocabulary> <n>  n random cases with a larger vocabulary, to compare by hand
"""
import json
import random
import sys

import torch
from transformers import LogitsProcessorList
from transformers.generation import logits_process as lp


def warp(options, logits):
    """In the order of GenerationMixin._get_logits_processor."""
    steps = LogitsProcessorList()
    if options.get("temperature", 1) != 1: steps.append(lp.TemperatureLogitsWarper(options["temperature"]))
    if options.get("top_k", 50): steps.append(lp.TopKLogitsWarper(options.get("top_k", 50)))
    if options.get("top_p", 1) < 1: steps.append(lp.TopPLogitsWarper(options["top_p"]))
    if "min_p" in options: steps.append(lp.MinPLogitsWarper(options["min_p"]))
    if options.get("typical_p", 1) < 1: steps.append(lp.TypicalLogitsWarper(options["typical_p"]))
    if "epsilon_cutoff" in options: steps.append(lp.EpsilonLogitsWarper(options["epsilon_cutoff"]))
    if "eta_cutoff" in options: steps.append(lp.EtaLogitsWarper(options["eta_cutoff"]))
    # float64, so that the reference does not depend on rounding errors of a long sum.
    return steps(None, torch.tensor([logits], dtype=torch.float32).double())[0]


def process(options, prompt, ids, max_length, logits):
    eos = torch.tensor(options.get("eos_token_id", [0]))
    steps = LogitsProcessorList()
    if "sequence_bias" in options: steps.append(lp.SequenceBiasLogitsProcessor(options["sequence_bias"]))
    if "repetition_penalty" in options: steps.append(lp.RepetitionPenaltyLogitsProcessor(options["repetition_penalty"]))
    if "no_repeat_ngram_size" in options: steps.append(lp.NoRepeatNGramLogitsProcessor(options["no_repeat_ngram_size"]))
    if "bad_words_ids" in options: steps.append(lp.NoBadWordsLogitsProcessor(options["bad_words_ids"], eos))
    if "min_length" in options: steps.append(lp.MinLengthLogitsProcessor(options["min_length"], eos))
    if "min_new_tokens" in options: steps.append(lp.MinNewTokensLengthLogitsProcessor(prompt, options["min_new_tokens"], eos))
    if "forced_bos_token_id" in options: steps.append(lp.ForcedBOSTokenLogitsProcessor(options["forced_bos_token_id"]))
    if "forced_eos_token_id" in options: steps.append(lp.ForcedEOSTokenLogitsProcessor(max_length, torch.tensor(options["forced_eos_token_id"])))
    if "exponential_decay_length_penalty" in options:
        steps.append(lp.ExponentialDecayLengthPenalty(tuple(options["exponential_decay_length_penalty"]), eos, prompt))
    if "suppress_tokens" in options: steps.append(lp.SuppressTokensLogitsProcessor(options["suppress_tokens"]))
    if "begin_suppress_tokens" in options: steps.append(lp.SuppressTokensAtBeginLogitsProcessor(options["begin_suppress_tokens"], prompt))
    return steps(torch.tensor([ids]), torch.tensor([logits], dtype=torch.float32))[0]


def random_logits(rng, size, spread, digits):
    out = [round(rng.gauss(0, spread), digits) for _ in range(size)]
    for i in rng.sample(range(size), size // 20): out[i] = None  # ruled out before
    return out


def floats(logits): return [float("-inf") if x is None else x for x in logits]
def numbers(t): return [None if x == float("-inf") else x for x in t.tolist()]


def random_options(rng):
    o = {"top_k": rng.choice([0, 0, 1, 5, 40, 200])}
    if rng.random() < 0.5: o["temperature"] = rng.choice([0.3, 0.7, 1.3, 2.0])
    for name, values in {"top_p": [0.1, 0.5, 0.9, 0.95, 0.999], "min_p": [0.01, 0.05, 0.3], "typical_p": [0.2, 0.5, 0.95],
                         "epsilon_cutoff": [3e-4, 9e-3], "eta_cutoff": [3e-4, 2e-2]}.items():
        if rng.random() < 0.35: o[name] = rng.choice(values)
    return o


def main():
    path, size, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120, int(sys.argv[3]) if len(sys.argv) > 3 else 60
    rng = random.Random(size)
    warpers = []
    alone = [{"top_k": 0}, {}, {"top_k": 3}, {"top_k": 0, "top_p": 0.9}, {"top_k": 0, "min_p": 0.1}, {"top_k": 0, "typical_p": 0.7},
             {"top_k": 0, "epsilon_cutoff": 5e-3}, {"top_k": 0, "eta_cutoff": 1e-2}, {"top_k": 0, "top_p": 0.0}]
    for i in range(count):
        options = alone[i] if i < len(alone) else random_options(rng)
        # With one digit, many logits are equal.
        tied = i % 5 == 4 and not ({"top_p", "typical_p"} & options.keys())
        logits = random_logits(rng, size, rng.choice([0.5, 2, 4]), 1 if tied else 5)
        kept = warp(options, floats(logits))
        warpers.append({"options": options, "logits": logits, "kept": torch.isfinite(kept).nonzero()[:, 0].tolist()})
    processors = []
    if size <= 1000:
        for options in [
            {"repetition_penalty": 1.3}, {"repetition_penalty": 0.8}, {"no_repeat_ngram_size": 1}, {"no_repeat_ngram_size": 2}, {"no_repeat_ngram_size": 3},
            {"sequence_bias": [[[5], 2.5], [[3, 4, 6], -7.0], [[9, 4, 7], 1.0]]}, {"bad_words_ids": [[1], [2], [3, 4, 8], [4, 3, 8]], "eos_token_id": [2, 7]},
            {"min_length": 9, "eos_token_id": [2, 7]}, {"min_length": 8, "eos_token_id": [2]}, {"min_new_tokens": 4, "eos_token_id": [2]}, {"min_new_tokens": 3, "eos_token_id": [2]},
            {"forced_eos_token_id": [2, 5]}, {"exponential_decay_length_penalty": [1, 1.5], "eos_token_id": [2, 7]}, {"suppress_tokens": [0, 8]}, {"begin_suppress_tokens": [0, 8]},
            {"repetition_penalty": 1.1, "no_repeat_ngram_size": 2, "suppress_tokens": [1]},
        ]:
            for ids, prompt, max_length in [([1, 3, 4, 1, 3, 4, 3, 4], 5, 9), ([1, 3, 4, 3, 4], 5, 20), ([6], 1, 20)]:
                logits = [round(rng.gauss(0, 2), 5) for _ in range(12)]
                processors.append({"options": options, "prompt": prompt, "ids": ids, "max_length": max_length, "logits": logits,
                                   "expected": numbers(process(options, prompt, ids, max_length, logits))})
        for ids, prompt in [([6], 1), ([6, 3], 1)]:
            options = {"forced_bos_token_id": 4}
            logits = [round(rng.gauss(0, 2), 5) for _ in range(12)]
            processors.append({"options": options, "prompt": prompt, "ids": ids, "max_length": 20, "logits": logits,
                               "expected": numbers(process(options, prompt, ids, 20, logits))})
    with open(path, "w") as f:
        json.dump({"warpers": warpers, "processors": processors}, f, separators=(",", ":"))


main()
