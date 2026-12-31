"""The Python binding with small graphs: pip install '.[onnxruntime,test]' && pytest"""

import gc
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import transformers_cpp
from transformers_cpp import AutoCache, Cancelled, DynamicCache, Error, Model, Runtime, StaticCache, Stop, _values, pipeline

FIXTURES = Path(__file__).parent.parent / "fixtures"
IDS = [27, 29, 24, 13, 18, 19, 20, 12]  # as natively
TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}{% for t in tools or [] %} {{ t.name }}{% endfor %}{% if add_generation_prompt %} w3{% endif %}"


@pytest.fixture(scope="module")
def runtime():
    return Runtime("ort", os.environ.get("TFCPP_ORT_LIBRARY"))


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    directory = tmp_path_factory.mktemp("模型")  # paths are UTF-8
    (directory / "onnx").mkdir()
    shutil.copy(FIXTURES / "generation/growing.onnx", directory / "onnx/model.onnx")
    files = {
        "config.json": {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "max_position_embeddings": 32},
        "tokenizer.json": {"added_tokens": [], "pre_tokenizer": {"type": "WhitespaceSplit"}, "model": {"type": "WordLevel", "unk_token": "w0", "vocab": {f"w{i}": i for i in range(32)}}},
        "tokenizer_config.json": {"chat_template": TEMPLATE},
    }
    for name, value in files.items():
        (directory / name).write_text(json.dumps(value), encoding="utf-8")
    with Model(directory) as model:
        yield model


@pytest.fixture(scope="module")
def generate(runtime, model):
    with pipeline("text-generation", model, runtime=runtime, providers=["CPU"], intra_op_threads=1) as generate:
        yield generate


def test_files(model):
    assert any(f["name"] == "onnx/model.onnx" and f["size"] > 0 for f in model.files)
    assert model.json("config.json")["model_type"] == "gpt2"
    with pytest.raises(Error, match=r"nope\.json"):
        model.text("nope.json")
    with pytest.raises(Error):
        Model("/nope/模型")


def test_one_input_and_a_batch(generate):
    one = generate("w1 w2 w3", max_new_tokens=8)
    assert one["ids"] == IDS and one["finish_reason"] == "length"
    assert [r["ids"] for r in generate(["w1 w2 w3"] * 2, max_new_tokens=np.int64(8), top_k=None)] == [IDS] * 2
    assert generate([], max_new_tokens=8) == []


def test_threads(generate):
    results = []
    threads = [threading.Thread(target=lambda: results.append(generate("w1 w2 w3", max_new_tokens=8)["ids"])) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [IDS] * 6


def test_chats(model, generate):
    messages = [{"role": "user", "content": "w1"}]
    chat = {"messages": messages, "tools": [{"name": "w2"}], "add_generation_prompt": True}
    assert model.chat_text(chat) == "w1 w2 w3"
    assert model.chat_text(messages) == "w1"
    assert generate(chat, max_new_tokens=8)["ids"] == IDS
    assert isinstance(generate(messages, max_new_tokens=1), dict)


def test_text_as_it_is_made(generate):
    parts = []
    whole = generate("w1 w2 w3", max_new_tokens=8, on_text=parts.append)
    assert len(parts) > 1 and "".join(parts) == whole["text"]
    indices = set()
    generate(["w1 w2 w3"] * 2, max_new_tokens=8, on_text=lambda text, index: indices.add(index))
    assert indices == {0, 1}
    assert len(generate("w1 w2 w3", max_new_tokens=8, on_text=lambda text: False)["ids"]) < 8

    def interrupted(text):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate("w1 w2 w3", max_new_tokens=8, on_text=interrupted)
    with pytest.raises(RuntimeError, match="is running"):  # and it does not wait for itself
        generate("w1 w2 w3", max_new_tokens=8, on_text=lambda text: generate("w1"))
    with pytest.raises(RuntimeError, match="is running"):
        generate("w1 w2 w3", max_new_tokens=8, on_text=lambda text: generate.close())
    assert generate("w1 w2 w3", max_new_tokens=8)["ids"] == IDS  # still works


def test_stop(generate):
    stop = Stop()
    results = generate(["w1 w2 w3"] * 2, max_new_tokens=28, stop=stop, on_text=lambda text, index: stop.request())
    assert [(r["finish_reason"], r["ids"]) for r in results] == [("cancelled", IDS[:1])] * 2
    assert stop.requested
    assert generate("w1 w2 w3", max_new_tokens=8, stop=stop)["ids"] == []  # it stays requested
    assert generate("w1 w2 w3", max_new_tokens=8, stop=Stop())["ids"] == IDS


def test_stop_without_text(runtime, tmp_path):
    (tmp_path / "onnx").mkdir()
    shutil.copy(FIXTURES / "generation/growing.onnx", tmp_path / "onnx/model.onnx")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bert", "architectures": ["BertModel"]}))
    vocabulary = {f"w{i}": i for i in range(32)}
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [], "pre_tokenizer": {"type": "WhitespaceSplit"}, "model": {"type": "WordLevel", "unk_token": "w0", "vocab": vocabulary}}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "w0"}))
    stop = Stop()
    stop.request()
    with pytest.raises(Cancelled):
        pipeline("feature-extraction", tmp_path, runtime=runtime)("w1", stop=stop)


def run(model, code):
    start = """
import signal, sys, threading, time, _thread
from transformers_cpp import Runtime, pipeline
signal.signal(signal.SIGINT, signal.default_int_handler)  # tests that run in the background would ignore it
generate = pipeline("text-generation", sys.argv[1], runtime=Runtime("ort", sys.argv[2] or None))
"""
    return subprocess.run([sys.executable, "-c", start + code, model.path, os.environ.get("TFCPP_ORT_LIBRARY", "")], capture_output=True, text=True, timeout=60)


def test_ctrl_c(model):
    done = run(model, """
for _ in range(20):
    threading.Timer(0.02, _thread.interrupt_main).start()
    try:
        while True:
            generate("w1 w2 w3", max_new_tokens=28)
    except KeyboardInterrupt:
        pass
print("done")
""")  # fmt: skip
    assert (done.returncode, done.stdout.strip()) == (0, "done"), done.stderr
    assert "ignored" not in done.stderr


def test_ctrl_c_before_there_is_text(model):
    done = run(model, """
many = ["w1 w2 w3"] * 100000
threading.Timer(0.3, lambda: signal.raise_signal(signal.SIGINT)).start()
begin = time.monotonic()
try:
    generate(many, max_new_tokens=28)
except KeyboardInterrupt:
    print("done" if time.monotonic() - begin < 5 else "late")
""")  # fmt: skip
    assert (done.returncode, done.stdout.strip()) == (0, "done"), done.stderr


def test_exit_while_a_thread_runs(model):
    done = run(model, """
def forever():
    while True:
        generate("w1 w2 w3", max_new_tokens=28)
threading.excepthook = lambda _: None
threading.Thread(target=forever, daemon=True).start()
time.sleep(0.1)
""")  # fmt: skip
    assert done.returncode == 0, done.stderr


def test_errors(runtime, model, generate):
    with pytest.raises(Error, match="nope"):
        runtime.register_provider("Nope", "/nope/libnope.so")
    with pytest.raises(Error, match="unknown task 'no-task'"):
        pipeline("no-task", model, runtime=runtime)
    with pytest.raises(Error, match="Nope"):
        pipeline("text-generation", model, runtime=runtime, providers=["Nope"])
    with pytest.raises(Error, match="number"):
        generate("w1", max_new_tokens="x")
    with pytest.raises(Error, match="voice-activity-detection"):
        generate.stream(16000)
    with pytest.raises(TypeError, match="object"):
        generate(object())
    once = pipeline("text-generation", model, runtime=runtime)
    once.close()
    once.close()
    with pytest.raises(RuntimeError, match="is closed"):
        once("w1")


def test_a_pipeline_outlives_its_model(runtime, model):
    generate = pipeline("text-generation", Path(model.path), runtime=runtime)
    gc.collect()
    assert generate("w1 w2 w3", max_new_tokens=8)["ids"] == IDS


def test_arrays_of_inputs():
    data = []
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    assert _values.pack(image[:, ::-1], data) == {"data": {"$data": 0, "size": 24}, "width": 4, "height": 2}
    assert data[0].tobytes() == image[:, ::-1].tobytes()  # contiguous
    for name in ("data", "array"):
        audio = _values.pack({name: np.zeros(5), "sampling_rate": 8000}, data)
        assert audio == {"data": {"$data": len(data) - 1, "size": 20}, "sampling_rate": 8000}  # 32 bits
    assert _values.pack({"image": Path("a.png")}, data) == {"image": {"$file": "a.png"}}
    for wrong in (np.zeros((2, 2)), {"data": np.zeros(4, np.int16), "sampling_rate": 1}, {"data": np.zeros((4, 2)), "sampling_rate": 1}):
        with pytest.raises(TypeError):
            _values.pack(wrong, data)


def test_pillow_images():
    images = pytest.importorskip("PIL.Image")
    for mode, bytes_per_pixel in (("L", 1), ("RGB", 3), ("RGBA", 4), ("P", 3), ("1", 3)):
        data = []
        packed = _values.pack(images.new(mode, (4, 2)), data)
        assert (packed["width"], packed["height"], packed["data"]["size"]) == (4, 2, 8 * bytes_per_pixel)


def test_all_names_are_there():
    for name in transformers_cpp.__all__:
        assert getattr(transformers_cpp, name).__doc__


def test_a_cache_for_later(runtime, model, generate, tmp_path):
    long = "w1 w2 w3 w4 w5 w6"
    expected = generate(long + " w7", max_new_tokens=8)["ids"]
    with AutoCache() as cache, pipeline("text-generation", model, runtime=runtime, providers=["CPU"]) as other:
        assert (cache.implementation, cache.length, cache.reused) == ("auto", 0, 0)
        with pytest.raises(Error, match="empty"):
            cache.save()
        generate(long, max_new_tokens=8, cache=cache)
        assert (cache.implementation, cache.reused) == ("dynamic", 0)
        saved = cache.save()
        path = tmp_path / "快取.safetensors"
        assert cache.save(path) is None and path.read_bytes() == saved
        for file in (saved, path, str(path)):
            for kind in (AutoCache, DynamicCache):
                with kind.load(file) as loaded:
                    assert isinstance(loaded, kind) and loaded.length == cache.length
                    assert other(long + " w7", max_new_tokens=8, cache=loaded)["ids"] == expected
                    assert loaded.reused == 6
        with pytest.raises(Error, match="cannot load the cache"):
            AutoCache.load(b"x" * 20)
        cache.clear()
        assert cache.length == 0
        with StaticCache(10) as small:  # on the CPU, the attention becomes one operator, which writes in place
            assert len(generate(long, max_new_tokens=8, cache=small)["ids"]) == 4 and small.implementation == "static"
        with pytest.raises(Error, match="needs max_cache_len"):
            generate(long, cache=StaticCache())
        with pytest.raises(TypeError, match="must be an AutoCache"):
            generate(long, cache={})
        with pytest.raises(Error, match="no option reuse_cache"):
            generate(long, reuse_cache=True)

        # Another call cannot have it at the same time, and its own on_text neither.
        failed = []

        def on_text(_):
            thread = threading.Thread(target=lambda: failed.append(pytest.raises(Error, other, long, cache=cache).value))
            thread.start()
            thread.join()
            return False

        generate(long, max_new_tokens=8, cache=cache, on_text=on_text)
        assert "in use" in str(failed[0])
        generate(long, max_new_tokens=8, cache=cache)
    with pytest.raises(RuntimeError, match="closed"):
        generate(long, cache=cache)


def test_speech_recognition_gets_its_options(runtime, tmp_path):
    (tmp_path / "onnx").mkdir()
    shutil.copy(FIXTURES / "speech/ctc.onnx", tmp_path / "onnx/model.onnx")
    files = {
        "config.json": {"model_type": "wav2vec2", "architectures": ["Wav2Vec2ForCTC"], "pad_token_id": 0},
        "preprocessor_config.json": {"feature_extractor_type": "Wav2Vec2FeatureExtractor", "sampling_rate": 16000, "do_normalize": False},
        "tokenizer.json": {"added_tokens": [], "decoder": {"type": "CTC", "pad_token": "_", "word_delimiter_token": "|", "cleanup": False}, "model": {"type": "WordLevel", "unk_token": "_", "vocab": {"_": 0, "a": 1, "b": 2, "|": 3}}},
    }
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    audio = {"data": np.eye(4, dtype=np.float32)[[1, 0, 2]].ravel(), "sampling_rate": 16000}
    with pipeline("automatic-speech-recognition", tmp_path, runtime=runtime, providers=["CPU"]) as transcribe:
        assert transcribe(audio, num_beams=1, hotwords=[], hotwords_score=2)["text"] == "ab"
        with pytest.raises(Error, match="does not support hotwords"):
            transcribe(audio, hotwords=["ab"])
        with pytest.raises(Error, match="no beam search"):
            transcribe(audio, num_beams=2)
        with pytest.raises(Error, match="does not take a cache"):
            transcribe(audio, cache=AutoCache())


def test_voices_and_speakers(runtime, generate, tmp_path):
    for name in ("onnx", "voices"):
        (tmp_path / name).mkdir()
    shutil.copy(FIXTURES / "speech/style.onnx", tmp_path / "onnx/model.onnx")
    files = {
        "config.json": {"model_type": "style_text_to_speech_2"},
        "tokenizer.json": {"added_tokens": [], "pre_tokenizer": {"type": "WhitespaceSplit"}, "model": {"type": "WordLevel", "unk_token": "a", "vocab": {"a": 0}}},
        "tokenizer_config.json": {},
    }
    for name, value in files.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    np.full(256, 0.25, np.float32).tofile(tmp_path / "voices/amy.bin")
    recording = {"data": np.zeros(3, np.float32), "sampling_rate": 24000}
    with pipeline("text-to-audio", tmp_path, runtime=runtime, providers=["CPU"]) as speak:
        assert speak("a", voice="amy", speed=2)["data"].tolist() == [0.25, 0.25, 2]
        with pytest.raises(Error, match="only: amy"):
            speak("a", voice="dan")
        with pytest.raises(Error, match="cannot load the speaker"):
            speak("a", speaker=b"abc")
        with pytest.raises(Error, match="does not speak like a recording"):
            speak.create_speaker(recording)
    with pytest.raises(TypeError, match="only text-to-audio"):
        generate.create_speaker(recording)
