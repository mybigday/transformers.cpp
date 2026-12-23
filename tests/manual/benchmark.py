"""Measures what docs/benchmarks.md has, and prints its tables:

    python benchmark.py benchmark.json [text | speech | parts | phone]...

benchmark.json says where things are on this computer; a program that is left out is not measured:

    {
      "models": "models/onnx-community",
      "gguf": "directory with <name>-Q4_0.gguf files",
      "work": "directory for the files that `tfcpp optimize` makes",
      "audio": "16 kHz mono .wav file",
      "transformers.js": "transformers.node.mjs",
      "llama.cpp": "directory with llama-bench",
      "python": "a Python with the libraries that benchmark_parts.py needs",
      "phone": {"adb": "adb", "build": "build-android", "onnxruntime": "libonnxruntime.so", "llama.cpp": "directory with llama-bench"}
    }

Every number is made in the same way. Programs take turns, for ROUNDS rounds, and each is a new process that does the work RUNS times after
once to warm up. A speed is the median of all runs, and memory is the largest that the process had (its maximum resident set).
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROUNDS, RUNS, THREADS, TOKENS = 3, 3, 8, 64
PHONE_THREADS, PHONE_WORDS = 2, 25
ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("BUILD", ROOT / "build"))
OURS, OPTIMIZED, JS, LLAMA = "transformers.cpp", "after `tfcpp optimize`", "transformers.js", "llama.cpp"

# Name, directory of the ONNX files, GGUF file, whether `tfcpp optimize` changes it
TEXT = [
    ("SmolLM2 135M", "SmolLM2-135M-Instruct-ONNX", "SmolLM2-135M-Instruct", True),
    ("Gemma 3 270M", "gemma-3-270m-it-ONNX", "gemma-3-270m-it", False),
    ("LFM2 350M", "LFM2-350M-ONNX", "LFM2-350M", False),
    ("Qwen2.5 0.5B", "Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct", True),
    ("Qwen3.5 0.8B", "Qwen3.5-0.8B-ONNX", "Qwen3.5-0.8B", False),
]
PHONE = [TEXT[0], TEXT[2]]
SPEECH = [("Whisper tiny", "whisper-tiny", "fp32"), ("Moonshine tiny", "moonshine-tiny-ONNX", "fp32"), ("Parakeet CTC 0.6B", "parakeet-ctc-0.6b-ONNX", "q4")]


def prompt(sentences):
    return "".join(f"The quick brown fox jumps over lazy dog number {i}. " for i in range(sentences))


def run(command, env=None):
    """What a program printed, and its peak memory in MB."""
    with tempfile.TemporaryFile("w+") as out:
        process = subprocess.Popen([str(c) for c in command], stdout=out, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        text = out.read()
    if process.returncode:
        raise SystemExit(f"{command[:3]} failed:\n{text[-2000:]}")
    return text, usage.ru_maxrss / 1024


class Results:
    def __init__(self):
        self.values = {}

    def add(self, row, column, metric, values):
        self.values.setdefault((metric, row, column), []).extend(values)
        print(f"  {row}, {column}, {metric}: {' '.join(f'{v:.1f}' for v in values)}", file=sys.stderr, flush=True)

    def table(self, metric, first, unit=""):
        rows = list(dict.fromkeys(r for m, r, _ in self.values if m == metric))
        columns = list(dict.fromkeys(c for m, _, c in self.values if m == metric))
        print(f"\n| {first} | " + " | ".join(columns) + " |\n|---|" + "---:|" * len(columns))
        for row in rows:
            cells = []
            for column in columns:
                values = self.values.get((metric, row, column))
                value = values and (max(values) if metric == "memory" else statistics.median(values))
                cells.append("–" if value is None else f"{value:.3g}{unit}" if value < 100 else f"{value:.0f}{unit}")
            print(f"| {row} | " + " | ".join(cells) + " |")


def speeds(text):
    """Of the lines of generate.cpp and benchmark.mjs: prompt tokens, and tokens per second of the prompt and after it, without the first run."""
    lines = re.findall(r"(\d+) prompt tokens .*? after ([\d.]+) ms; \d+ tokens, ([\d.]+) per second", text)[1:]
    return int(lines[0][0]), [int(n) / float(t) * 1000 for n, t, _ in lines], [float(s) for *_, s in lines]


def llama_speeds(text):
    return [t["n_prompt" if t["n_prompt"] else "n_gen"] / ns * 1e9 for t in json.loads(text[text.index("[") : text.rindex("]") + 1]) for ns in t["samples_ns"]]


def text(config, results):
    question = prompt(75)
    models = Path(config["models"])
    for name, onnx, gguf, optimize in TEXT:
        ours = [(OURS, models / onnx)]
        if optimize:
            optimized = Path(config["work"]) / onnx
            if not optimized.exists():
                run([BUILD / "tfcpp", "optimize", models / onnx, optimized, "--dtype", "q4"])
            ours.append((OPTIMIZED, optimized))
        for _ in range(ROUNDS):
            for label, model in ours:
                out, memory = run([BUILD / "tests/generate", model, "--dtype", "q4", "--greedy", "--quiet", "--tokens", TOKENS, "--threads", THREADS, "--repeat", RUNS + 1, question])
                length, before, after = speeds(out)
                results.add(name, label, "generation", after)
                results.add(name, label, "prompt", before)
                results.add(name, label, "memory", [memory])
            if "transformers.js" in config:
                out, memory = run(["node", ROOT / "tests/manual/benchmark.mjs", config["transformers.js"], models, onnx, "q4", THREADS, RUNS + 1, "text", TOKENS, question])
                same, before, after = speeds(out)
                assert same == length, (same, length)
                results.add(name, JS, "generation", after)
                results.add(name, JS, "prompt", before)
                results.add(name, JS, "memory", [memory])
            if "llama.cpp" in config:
                bench = [Path(config["llama.cpp"]) / "llama-bench", "-m", Path(config["gguf"]) / f"{gguf}-Q4_0.gguf", "-t", THREADS, "-ngl", 0, "-r", RUNS, "-o", "json"]
                env = {"LD_LIBRARY_PATH": config["llama.cpp"]}
                out, memory = run([*bench, "-p", 0, "-n", TOKENS, "-d", length], env)
                results.add(name, LLAMA, "generation", llama_speeds(out))
                results.add(name, LLAMA, "memory", [memory])
                results.add(name, LLAMA, "prompt", llama_speeds(run([*bench, "-p", length, "-n", 0], env)[0]))
    print("\nTokens per second after the prompt")
    results.table("generation", "Model")
    print("\nTokens of the prompt per second")
    results.table("prompt", "Model")
    print("\nPeak memory")
    results.table("memory", "Model", " MB")


def speech(config, results):
    models = Path(config["models"])
    for name, model, dtype in SPEECH:
        for _ in range(ROUNDS):
            for label, command in [
                (OURS, [BUILD / "tests/transcribe", models / model, config["audio"], "--dtype", dtype, "--threads", THREADS, "--repeat", RUNS + 1]),
                (JS, "transformers.js" in config and ["node", ROOT / "tests/manual/benchmark.mjs", config["transformers.js"], models, model, dtype, THREADS, RUNS + 1, "speech", config["audio"]]),
            ]:
                if command:
                    out, memory = run(command)
                    results.add(name, label, "speech", [float(x) for x in re.findall(r"([\d.]+) times as fast", out)[1:]])
                    results.add(name, label, "speech memory", [memory])
    print("\nSeconds of audio per second")
    results.table("speech", "Model")
    print("\nPeak memory")
    results.table("speech memory", "Model", " MB")


def parts(config, results):
    tokenizer, document = Path(config["models"]) / TEXT[0][1] / "tokenizer.json", ROOT / "LICENSE"
    rows = {
        "tokenizer": "Encode 11 KB of English, BPE",
        "mel": "Whisper features of 30 s of audio",
        "resize": "Resize an image, 1920 x 1080 to 224 x 224, bicubic",
        "sample": "Choose 1 of 49152 tokens, with temperature, top_k and top_p",
    }
    for _ in range(ROUNDS):
        out = "".join(run([BUILD / "tests" / p, *a])[0] for p, a in [("bench_tokenizer", [tokenizer, document]), ("bench_processor", []), ("bench_generation", [])])
        find = lambda pattern: min(float(x) for x in re.findall(pattern, out))
        times = {
            "tokenizer": find(r"tokens: ([\d.]+) ms"),
            "mel": find(r"30 s of audio, WhisperFeatureExtractor: ([\d.]+) ms"),
            "resize": find(r"1920 x 1080 to 224 x 224, bicubic, \w+: ([\d.]+) ms"),
            "sample": find(r'49152 .*"top_k": 64.*?([\d.]+) us') / 1000,
        }
        for key, value in times.items():
            results.add(rows[key], OURS, "part", [value])
        if "python" in config:
            for key, value in re.findall(r"^(\w+) ([\d.]+)$", run([config["python"], ROOT / "tests/manual/benchmark_parts.py", tokenizer, document])[0], re.M):
                results.add(rows[key], "Python", "part", [float(value)])
    print("\nMilliseconds, on one thread")
    results.table("part", "")


def phone(config, results):
    phone = config["phone"]
    directory = "/data/local/tmp/tfcpp-benchmark"
    question = prompt(PHONE_WORDS)
    adb = lambda *a: subprocess.run([phone["adb"], *map(str, a)], check=True, capture_output=True, text=True).stdout
    shell = lambda command: adb("shell", f"cd {directory} && LD_LIBRARY_PATH=. {command} 2>&1")
    if adb("shell", f"test -e {directory} && echo yes || true").strip():
        raise SystemExit(f"{directory} exists on the phone")
    adb("shell", f"mkdir -p {directory}")
    try:
        adb("push", Path(phone["build"]) / "tests/generate", phone["onnxruntime"], *(p for p in Path(phone["llama.cpp"]).iterdir() if p.is_file()), directory)
        for name, onnx, gguf, _ in PHONE:
            adb("push", Path(config["models"]) / onnx, f"{directory}/{onnx}")
            adb("push", Path(config["gguf"]) / f"{gguf}-Q4_0.gguf", directory)
        for _ in range(ROUNDS):  # all models in each round, as a phone gets slower while it is warm
            for name, onnx, gguf, _ in PHONE:
                out = shell(f"TFCPP_ORT_LIBRARY=./libonnxruntime.so ./generate {onnx} --dtype q4 --greedy --quiet --tokens {TOKENS} --threads {PHONE_THREADS} --repeat {RUNS + 1} '{question}'")
                length, before, after = speeds(out)
                results.add(name, OURS, "phone generation", after)
                results.add(name, OURS, "phone prompt", before)
                bench = f"./llama-bench -m {gguf}-Q4_0.gguf -t {PHONE_THREADS} -ngl 0 -r {RUNS} -o json"
                results.add(name, LLAMA, "phone generation", llama_speeds(shell(f"{bench} -p 0 -n {TOKENS} -d {length}")))
                results.add(name, LLAMA, "phone prompt", llama_speeds(shell(f"{bench} -p {length} -n 0")))
    finally:
        adb("shell", f"rm -r {directory}")
    print("\nPhone: tokens per second after the prompt")
    results.table("phone generation", "Model")
    print("\nPhone: tokens of the prompt per second")
    results.table("phone prompt", "Model")


if __name__ == "__main__":
    settings = json.loads(Path(sys.argv[1]).read_text())
    for part in sys.argv[2:] or ["text", "speech", "parts", *(["phone"] if "phone" in settings else [])]:
        {"text": text, "speech": speech, "parts": parts, "phone": phone}[part](settings, Results())
