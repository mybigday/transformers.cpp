"""Runtimes, models and pipelines"""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import signal
import socket
import threading
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Union

import numpy as np

from ._library import Cancelled, Error, OnText, call, find_runtime, function, last_error
from ._values import bytes_of, dump, pack, pack_options, text_of, unpack

PathOrString = Union[str, "os.PathLike[str]"]

# A string is a file for these tasks, as it is for transformers.
FILE_TASKS = {
    "automatic-speech-recognition", "voice-activity-detection", "audio-classification", "zero-shot-audio-classification",
    "image-classification", "zero-shot-image-classification", "image-feature-extraction", "object-detection", "zero-shot-object-detection",
    "image-segmentation", "background-removal", "depth-estimation", "image-to-image", "image-to-text",
}  # fmt: skip
# And here, below these names
FILE_KEYS = {
    "document-question-answering": ("image",),
    "image-text-to-text": ("images", "audios"),
    "audio-text-to-text": ("images", "audios"),
    "any-to-any": ("images", "audios"),
}


def _with_files(task, value):
    if isinstance(value, str) and task in FILE_TASKS:
        return Path(value)
    if isinstance(value, dict) and task in FILE_KEYS:
        file = lambda one: Path(one) if isinstance(one, str) else one
        return {**value, **{key: [file(one) for one in value[key]] if isinstance(value[key], (list, tuple)) else file(value[key]) for key in FILE_KEYS[task] if value.get(key) is not None}}
    return value


def _is_chat(value):
    return len(value) > 0 and isinstance(value[0], Mapping) and "role" in value[0]


class _Run:
    """A call of the library that can be ended"""

    def __init__(self):
        self.handle = call("stop_new")
        self.requested = False

    def stop(self):
        self.requested = True
        function("stop_request")(self.handle)


class Stop:
    """Ends calls from another thread: request() ends every call that has this as `stop`, now or later."""

    def __init__(self):
        self._lock = threading.Lock()
        self._runs: set[_Run] = set()
        self._requested = False

    @property
    def requested(self) -> bool:
        return self._requested

    def request(self) -> None:
        with self._lock:
            self._requested = True
            for run in self._runs:
                run.stop()

    @contextmanager
    def _ends(self, run):
        with self._lock:
            self._runs.add(run)
            if self._requested:
                run.stop()
        try:
            yield
        finally:
            with self._lock:
                self._runs.discard(run)


# Python ends threads that still run when it exits, and it must not do so below the library, where on_text is called.
_runs = threading.Condition()
_running: set[_Run] = set()
_leaving = False


@contextmanager
def _counted():
    run = _Run()
    try:
        with _runs:
            if _leaving:
                raise RuntimeError("Python is about to exit")
            _running.add(run)
        try:
            yield run
        finally:
            with _runs:
                _running.discard(run)
                _runs.notify_all()
    finally:
        function("stop_free")(run.handle)


@atexit.register
def _leave():
    global _leaving
    with _runs:
        _leaving = True
        for run in _running:
            run.stop()
        _runs.wait_for(lambda: not _running)


@contextmanager
def _at_once(run):
    """Ends `run` at Ctrl+C. Python calls the handler only when the library calls on_text or is done, but it writes to a socket at once."""
    reader, writer = socket.socketpair()
    with reader, writer:
        writer.setblocking(False)
        before = signal.set_wakeup_fd(writer.fileno(), warn_on_full_buffer=False)
        if before != -1:  # of an event loop, which needs it
            signal.set_wakeup_fd(before)
            yield
            return

        def wait():
            while numbers := reader.recv(64):
                if signal.SIGINT in numbers:
                    run.stop()

        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        try:
            yield
        finally:
            signal.set_wakeup_fd(-1)
            writer.close()
            thread.join()


@contextmanager
def _interrupts(failed, run):
    """Puts what the handler of Ctrl+C raises into `failed`. Python calls it as soon as on_text begins, before that can catch anything."""
    handler = signal.getsignal(signal.SIGINT) if threading.current_thread() is threading.main_thread() else None
    if not callable(handler):  # another thread, or the application ignores it
        yield
        return

    def handle(number, frame):
        try:
            handler(number, frame)
        except BaseException as error:
            failed.append(error)

    signal.signal(signal.SIGINT, handle)
    try:
        # Another handler may want the run to go on.
        with _at_once(run) if handler is signal.default_int_handler else nullcontext():
            yield
    finally:
        signal.signal(signal.SIGINT, handler)


class _Handle:
    """Something of the library, which one thread at a time can use"""

    def __init__(self, handle, free):
        self._handle = handle
        self._lock = threading.RLock()
        self._busy = False
        self._free = weakref.finalize(self, function(free), handle)
        self._free.atexit = False  # threads can still use it then

    @contextmanager
    def _use(self):
        with self._lock:
            # Only the thread that has the lock gets here, so this is a call from its own on_text.
            if self._busy:
                raise RuntimeError(f"this {type(self).__name__} is running")
            if not self._free.alive:
                raise RuntimeError(f"this {type(self).__name__} is closed")
            self._busy = True
            try:
                yield self._handle
            finally:
                self._busy = False

    def close(self) -> None:
        """Frees the memory. Without this, it happens when nothing refers to the object any more."""
        with self._lock:
            if self._busy:
                raise RuntimeError(f"this {type(self).__name__} is running")
            self._free()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Runtime(_Handle):
    """ONNX Runtime ("ort") or LiteRT ("litert").

    `library` is the path of its library. Without one, it is that of the Python package `onnxruntime` or `ai-edge-litert`, or else the
    library with the usual name.
    """

    def __init__(self, name: str = "ort", library: PathOrString | None = None):
        path = os.fspath(library) if library is not None else find_runtime(name)
        super().__init__(call("runtime_open", name.encode(), os.fsencode(path) if path else None), "runtime_free")
        self.name = name
        self.version: str = function("runtime_version")(self._handle).decode()

    def register_provider(self, name: str, library: PathOrString) -> None:
        """Loads a library with an execution provider, by the name that it uses, such as "QNNExecutionProvider"."""
        with self._use() as handle:
            call("runtime_register_provider", handle, name.encode(), os.fsencode(library))


class Model(_Handle):
    """A GTUF file or the directory of a repo. The files must not change while it is in use."""

    def __init__(self, path: PathOrString):
        super().__init__(call("model_open", os.fsencode(path)), "model_free")
        self.path = os.fspath(path)

    @property
    def files(self) -> list[dict[str, Any]]:
        """The name and the size of each file"""
        with self._use() as handle:
            return json.loads(text_of(call("model_files", handle)))

    def text(self, name: str) -> str:
        with self._use() as handle:
            return text_of(call("model_text", handle, os.fsencode(name)))

    def json(self, name: str) -> Any:
        return json.loads(self.text(name))

    def chat_text(self, chat: Sequence[Mapping] | Mapping) -> str:
        """The text that the model gets for a chat, by its template"""
        with self._use() as handle:
            return text_of(call("model_chat_text", handle, dump(chat)))


class SpeechStream(_Handle):
    """Voice activity detection in audio that is still coming"""

    def push(self, samples: np.ndarray) -> dict[str, Any]:
        """Takes the next samples, as many as there are. Returns "events", "speaking", "time" and "probability"."""
        samples = np.asarray(samples)
        if samples.ndim != 1 or not np.issubdtype(samples.dtype, np.floating):
            raise TypeError(f"the samples must be floating point with one dimension, not {samples.dtype} with shape {samples.shape}")
        samples = np.ascontiguousarray(samples, np.float32)
        with self._use() as handle:
            return unpack(call("stream_push", handle, samples.ctypes.data, samples.size))

    def finish(self) -> dict[str, Any]:
        """Ends the audio."""
        with self._use() as handle:
            return unpack(call("stream_push", handle, None, 0))

    def set_options(self, **options: Any) -> None:
        with self._use() as handle:
            call("stream_set_options", handle, dump(options))

    def reset(self) -> None:
        with self._use() as handle:
            call("stream_reset", handle)


class Cache(_Handle):
    """What a model has computed for a text: the option `cache` of tasks that take chats, for one input at a time.

    A later call whose text begins in the same way, such as the next turn of a chat, computes only what is new. The kinds are AutoCache,
    DynamicCache and StaticCache; the graph of the model decides which ones work. Calls at the same time cannot share one.
    """

    _implementation = "auto"

    def __init__(self, **options: Any):
        if type(self) is Cache:
            raise TypeError("make an AutoCache, a DynamicCache or a StaticCache")
        super().__init__(call("cache_new", self._options(**options)), "cache_free")

    @classmethod
    def _options(cls, **options):
        return dump({"implementation": cls._implementation, **{key: value for key, value in options.items() if value is not None}})

    @classmethod
    def _load(cls, file, **options):
        given = cls._options(**options)
        if isinstance(file, (bytes, bytearray)):
            handle = call("cache_load", given, None, bytes(file), len(file))
        else:
            handle = call("cache_load", given, os.fsencode(file), None, 0)
        cache = cls.__new__(cls)
        _Handle.__init__(cache, handle, "cache_free")
        return cache

    @contextmanager
    def _use(self):
        if not self._lock.acquire(blocking=False):
            raise Error("the cache is in use by another call")
        try:
            with super()._use() as handle:
                yield handle
        finally:
            self._lock.release()

    def _info(self, name):
        with self._use() as handle:
            return json.loads(text_of(call("cache_info", handle)))[name]

    @property
    def implementation(self) -> str:
        """ "dynamic" or "static"; "auto" for an AutoCache before its first use"""
        return self._info("implementation")

    @property
    def length(self) -> int:
        """In tokens"""
        return self._info("length")

    @property
    def reused(self) -> int:
        """How many tokens of the last prompt it had already"""
        return self._info("reused")

    def save(self, path: PathOrString | None = None) -> bytes | None:
        """The cache as a file, for a later run of the program. With `path` it is written there, without a copy in memory.

        It is large, has the text in it, and is for this model only, in the same dtype. Raises an Error for prompts with images or audio.
        """
        with self._use() as handle:
            result = call("cache_save", handle, None if path is None else os.fsencode(path))
        try:
            if path is not None:
                return None
            data = function("result_data")(result, 0)
            return ctypes.string_at(data.data, data.size)
        finally:
            function("result_free")(result)

    def clear(self) -> None:
        """Frees the memory. It can be used again."""
        with self._use() as handle:
            call("cache_clear", handle)


class AutoCache(Cache):
    """The kind that fits the model. It works with every one."""

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def load(cls, file: bytes | PathOrString) -> AutoCache:
        """One that was saved, as bytes or a path. The first call with it raises an Error when it is of another model."""
        return cls._load(file)


class DynamicCache(Cache):
    """Grows with the text. Not for graphs that have the length in them."""

    _implementation = "dynamic"

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def load(cls, file: bytes | PathOrString) -> DynamicCache:
        """See AutoCache.load()."""
        return cls._load(file)


class StaticCache(Cache):
    """Has all its memory from the start, and ends the text when that is full.

    For graphs that have the length in them, such as those for NPUs, which do not need `max_cache_len`, and for those that write to
    memory of any length, which do. It is in tokens.
    """

    _implementation = "static"

    def __init__(self, max_cache_len: int | None = None) -> None:
        super().__init__(max_cache_len=max_cache_len)

    @classmethod
    def load(cls, file: bytes | PathOrString, max_cache_len: int | None = None) -> StaticCache:
        """See AutoCache.load()."""
        return cls._load(file, max_cache_len=max_cache_len)


class Pipeline(_Handle):
    """Made by pipeline(). Threads can share it: their calls run one after another."""

    def __init__(self, task: str, runtime: Runtime, model: Model, options: Mapping[str, Any]):
        with runtime._use() as r, model._use() as m:
            super().__init__(call("pipeline_new", r, m, task.encode(), dump(options)), "pipeline_free")
        self.task = task

    def __call__(self, inputs: Any, *, on_text: Callable[..., bool | None] | None = None, stop: Stop | None = None, cache: Cache | None = None, **options: Any) -> Any:
        """Runs the model. A list of inputs gives a list of outputs; a list of messages is one chat.

        `on_text(text)` gets text as it is made, and ends the output when it returns False. For a list of inputs it is
        `on_text(text, index)`. `stop` ends the run from another thread: tasks that make text return what they have until then, and others
        raise Cancelled. `cache` keeps what is computed for the next call. The other options are those of transformers, such as `max_new_tokens` and `top_k`.
        """
        return self._run(inputs, self.task, on_text, stop, options, cache)

    def create_speaker(self, recording: Any, *, stop: Stop | None = None) -> bytes:
        """What a model for text to audio makes of a recording: the option `speaker` of later calls, which then need not listen to it again.

        `recording` is a path or {"data": samples, "sampling_rate": rate}. The bytes are a file, for this model only, in every dtype.
        Chatterbox can do this; others raise an Error.
        """
        if self.task != "text-to-audio":
            raise TypeError("only text-to-audio has speakers")
        return self._run(Path(recording) if isinstance(recording, str) else recording, None, None, stop, {"create_speaker": True}).tobytes()

    def _run(self, inputs, files_of, on_text, stop, options, cache=None):
        if cache is not None and not isinstance(cache, Cache):
            raise TypeError("cache must be an AutoCache, a DynamicCache or a StaticCache")
        batch = isinstance(inputs, (list, tuple)) and not _is_chat(inputs)
        data: list[np.ndarray] = []
        given = dump([pack(_with_files(files_of, one), data) for one in (inputs if batch else [inputs])])
        # The library always calls back, as this is where Python sees Ctrl+C.
        packed = dump({**pack_options({key: value for key, value in options.items() if value is not None}, data), "on_text": 1})
        failed: list[BaseException] = []

        def guarded(_, index, text):
            try:
                if failed or _leaving:
                    return 0
                if on_text is None:
                    return 1
                part = text.decode("utf-8", "replace")
                return int((on_text(part, index) if batch else on_text(part)) is not False)
            except BaseException as error:  # it cannot go through the library
                failed.append(error)
                return 0

        with self._use() as handle, cache._use() if cache is not None else nullcontext() as held:
            with _counted() as run, stop._ends(run) if stop else nullcontext(), _interrupts(failed, run):
                result = function("pipeline_run")(handle, given, packed, bytes_of(data), len(data), OnText(guarded), None, held, run.handle)
                error = None if result else last_error()
            if failed:
                if result:
                    function("result_free")(result)
                raise failed[0]
            if not result:
                raise Cancelled(str(error)) if stop and stop.requested else error
            results = unpack(result)
        return results if batch else results[0]

    def stream(self, sampling_rate: int, **options: Any) -> SpeechStream:
        """Only for voice activity detection"""
        with self._use() as handle:
            return SpeechStream(call("stream_new", handle, sampling_rate, dump(options)), "stream_free")


_runtimes: dict[str, Runtime] = {}
_runtimes_lock = threading.Lock()


def _runtime(name):
    with _runtimes_lock:
        if name not in _runtimes:
            _runtimes[name] = Runtime(name)
        return _runtimes[name]


def pipeline(
    task: str,
    model: Model | PathOrString,
    *,
    runtime: Runtime | str = "ort",
    dtype: str | None = None,
    providers: Sequence[str | Mapping[str, Any]] = (),
    parts: Mapping[str, Model | PathOrString] | None = None,
    subfolder: str | None = None,
    graph_dtypes: Mapping[str, str] | None = None,
    config: Mapping[str, str] | None = None,
    intra_op_threads: int | None = None,
    **options: Any,
) -> Pipeline:
    """Makes a pipeline for a task of transformers, such as "text-generation".

    :param model: a GTUF file or the directory of a repo. Nothing is downloaded.
    :param runtime: "ort", "litert", or a Runtime
    :param dtype: which files to use, such as "q8"
    :param providers: execution providers in order of preference, such as "CUDA" or {"name": "QNN", "options": {...}}
    :param parts: other models that this one needs, by name
    :param subfolder: of the graphs; "onnx" by default
    :param graph_dtypes: the dtype of single graphs, by file name without the suffix
    :param config: entries for the session of the runtime
    """
    given = {
        **options,
        "dtype": dtype,
        "subfolder": subfolder,
        "graph_dtypes": dict(graph_dtypes) if graph_dtypes else None,
        "config": dict(config) if config else None,
        "intra_op_threads": intra_op_threads,
        "providers": [{"name": one} if isinstance(one, str) else dict(one) for one in providers],
        "parts": {name: part.path if isinstance(part, Model) else os.fspath(part) for name, part in (parts or {}).items()},
    }
    return Pipeline(
        task,
        runtime if isinstance(runtime, Runtime) else _runtime(runtime),
        model if isinstance(model, Model) else Model(model),
        {key: value for key, value in given.items() if value is not None},
    )
