"""The part of benchmark.py that measures the Python libraries which do the same as parts of this one, on one thread:

    python benchmark_parts.py <tokenizer.json> <text file>

Needs tokenizers, numpy, torch, transformers and Pillow.
"""
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import statistics
import sys
import time

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from transformers import LogitsProcessorList, WhisperFeatureExtractor
from transformers.generation import logits_process as lp

torch.set_num_threads(1)


def ms(run):
    times = []
    for _ in range(60):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


tokenizer = Tokenizer.from_file(sys.argv[1])
text = open(sys.argv[2], encoding="utf-8").read()
print(f"tokenizer {ms(lambda: tokenizer.encode(text))}")

extract = WhisperFeatureExtractor()
audio = np.random.default_rng(1).uniform(-0.5, 0.5, 30 * 16000).astype(np.float32)
print(f"mel {ms(lambda: extract(audio, sampling_rate=16000, return_tensors='np', device='cpu'))}")

photo = Image.fromarray(np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
print(f"resize {ms(lambda: photo.resize((224, 224), Image.Resampling.BICUBIC))}")

torch.manual_seed(1)
logits = torch.randn(1, 49152) * 2.5
logits[0, torch.randint(49152, (40,))] = 10 + 8 * torch.rand(40)
steps = LogitsProcessorList([lp.TemperatureLogitsWarper(0.7), lp.TopKLogitsWarper(64), lp.TopPLogitsWarper(0.95)])
print(f"sample {ms(lambda: torch.multinomial(steps(None, logits.clone()).softmax(-1), 1))}")
