"""The functions of bindings/c/tfcpp.h, and where the libraries are."""

import ctypes
import importlib.util
import os
import sys
from ctypes import CFUNCTYPE, POINTER, c_char_p, c_int, c_size_t, c_void_p
from pathlib import Path

ABI_VERSION = 2
NAMES = {"win32": "tfcpp.dll", "darwin": "libtfcpp.dylib"}

# Those of the packages onnxruntime and ai-edge-litert
RUNTIMES = {
    "ort": ("onnxruntime", "capi", {"win32": "onnxruntime.dll", "darwin": "libonnxruntime.*dylib"}, "libonnxruntime.so*"),
    "litert": ("ai_edge_litert", "", {"win32": "libLiteRt.dll", "darwin": "libLiteRt.dylib"}, "libLiteRt.so"),
}


class Error(RuntimeError):
    """What transformers.cpp could not do"""


class Cancelled(Error):
    """A run that a Stop has ended, of a task that has no text to return"""


class Bytes(ctypes.Structure):
    _fields_ = [("data", c_void_p), ("size", c_size_t)]


OnText = CFUNCTYPE(c_int, c_void_p, c_size_t, c_char_p)

FUNCTIONS = {
    "abi_version": (c_int, []),
    "error": (c_char_p, []),
    "runtime_open": (c_void_p, [c_char_p, c_char_p]),
    "runtime_version": (c_char_p, [c_void_p]),
    "runtime_register_provider": (c_int, [c_void_p, c_char_p, c_char_p]),
    "runtime_free": (None, [c_void_p]),
    "model_open": (c_void_p, [c_char_p]),
    "model_files": (c_void_p, [c_void_p]),
    "model_text": (c_void_p, [c_void_p, c_char_p]),
    "model_chat_text": (c_void_p, [c_void_p, c_char_p]),
    "model_free": (None, [c_void_p]),
    "pipeline_new": (c_void_p, [c_void_p, c_void_p, c_char_p, c_char_p]),
    "pipeline_run": (c_void_p, [c_void_p, c_char_p, c_char_p, POINTER(Bytes), c_size_t, OnText, c_void_p, c_void_p, c_void_p]),
    "pipeline_free": (None, [c_void_p]),
    "cache_new": (c_void_p, [c_char_p]),
    "cache_load": (c_void_p, [c_char_p, c_char_p, c_char_p, c_size_t]),
    "cache_save": (c_void_p, [c_void_p, c_char_p]),
    "cache_info": (c_void_p, [c_void_p]),
    "cache_clear": (c_int, [c_void_p]),
    "cache_free": (None, [c_void_p]),
    "stop_new": (c_void_p, []),
    "stop_request": (None, [c_void_p]),
    "stop_free": (None, [c_void_p]),
    "stream_new": (c_void_p, [c_void_p, c_int, c_char_p]),
    "stream_push": (c_void_p, [c_void_p, c_void_p, c_size_t]),
    "stream_reset": (c_int, [c_void_p]),
    "stream_set_options": (c_int, [c_void_p, c_char_p]),
    "stream_free": (None, [c_void_p]),
    "result_text": (c_char_p, [c_void_p]),
    "result_count": (c_size_t, [c_void_p]),
    "result_data": (Bytes, [c_void_p, c_size_t]),
    "result_free": (None, [c_void_p]),
}


def _load():
    path = Path(__file__).with_name(NAMES.get(sys.platform, "libtfcpp.so"))
    library = ctypes.CDLL(str(path))  # releases the GIL while a function runs
    for name, (result, arguments) in FUNCTIONS.items():
        function = getattr(library, "tfcpp_" + name)
        function.restype, function.argtypes = result, arguments
    if library.tfcpp_abi_version() != ABI_VERSION:
        raise ImportError(f"{path} is of another version of transformers_cpp")
    return library


_functions = _load()


def last_error():
    """Of the last call on this thread"""
    return Error(_functions.tfcpp_error().decode("utf-8", "replace"))


def call(name, *arguments):
    """Calls a function that returns NULL or 0 when it fails."""
    result = getattr(_functions, "tfcpp_" + name)(*arguments)
    if not result:
        raise last_error()
    return result


def function(name):
    return getattr(_functions, "tfcpp_" + name)


def find_runtime(name):
    """The library in the Python package of a runtime, without importing it, or None for the usual name"""
    if name not in RUNTIMES:
        return None
    package, directory, names, default = RUNTIMES[name]
    spec = importlib.util.find_spec(package)
    for root in (spec.submodule_search_locations or []) if spec else []:
        for path in sorted(Path(root, directory).glob(names.get(sys.platform, default))):
            return os.fspath(path)
    return None
