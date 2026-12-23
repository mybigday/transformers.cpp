"""What bench_generation measures, with transformers on one thread."""
import statistics
import time

import torch
from transformers import LogitsProcessorList
from transformers.generation import logits_process as lp

torch.set_num_threads(1)
torch.manual_seed(1)
for size in (49152, 262144):
    logits = torch.randn(1, size) * 2.5
    logits[0, torch.randint(size, (40,))] = 10 + 8 * torch.rand(40)
    for name, steps in [("greedy", None), ("all", []), ("top_k 50", [lp.TopKLogitsWarper(50)]), ("top_p 0.95", [lp.TopPLogitsWarper(0.95)]),
                        ("temperature 0.7, top_k 64, top_p 0.95", [lp.TemperatureLogitsWarper(0.7), lp.TopKLogitsWarper(64), lp.TopPLogitsWarper(0.95)]),
                        ("min_p 0.05", [lp.MinPLogitsWarper(0.05)]), ("typical_p 0.95", [lp.TypicalLogitsWarper(0.95)])]:
        times = []
        for _ in range(60):
            x = logits.clone()
            start = time.perf_counter()
            if steps is None:
                x.argmax(-1)
            else:
                torch.multinomial(LogitsProcessorList(steps)(None, x).softmax(-1), 1)
            times.append((time.perf_counter() - start) * 1e6)
        print(f"{size:7} {name:45} {statistics.median(times):8.1f} us")
