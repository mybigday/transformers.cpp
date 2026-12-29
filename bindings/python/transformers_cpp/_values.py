"""Python values as the JSON of bindings/c/tfcpp.h, and back. Arrays stay outside of it, as bytes."""

import ctypes
import json
import os

import numpy as np

from ._library import Bytes, function


def _array(array, data):
    # What the library reads is 8-bit pixels and 32-bit floats.
    if array.dtype != np.uint8:
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"an array of {array.dtype}: images must be uint8, and audio must be floating point from -1 to 1")
        array = array.astype(np.float32, copy=False)
    array = np.ascontiguousarray(array)
    data.append(array)
    return {"$data": len(data) - 1, "size": array.nbytes}


def _image(array, data):
    if array.dtype != np.uint8 or array.ndim not in (2, 3):
        raise TypeError(f"an array of {array.dtype} with shape {array.shape} is not an image: that is uint8 with (height, width) or (height, width, channels). Audio is {{'data': samples, 'sampling_rate': rate}}")
    return {"data": _array(array, data), "width": array.shape[1], "height": array.shape[0]}


def _audio(audio, data):
    key = "data" if "data" in audio else "array"
    samples = np.asarray(audio[key])
    if samples.dtype == np.uint8 or samples.ndim != 1:
        raise TypeError(f"the samples of an audio must be floating point with one dimension, not {samples.dtype} with shape {samples.shape}")
    return {**{name: pack(value, data) for name, value in audio.items() if name != key}, "data": _array(samples, data)}


def _is_pillow_image(value):
    return hasattr(value, "getbands") and hasattr(value, "convert")


def pack(value, data):
    """Makes `value` ready for JSON. Arrays go to the list `data`, which must live as long as they are used."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return {"$file": os.fspath(value)}
    if _is_pillow_image(value):
        return _image(np.asarray(value if value.mode in ("L", "RGB", "RGBA") else value.convert("RGB")), data)
    if isinstance(value, np.ndarray):
        return _image(value, data)
    if isinstance(value, dict):
        if "sampling_rate" in value and ("data" in value or "array" in value):  # "array" is that of the package datasets
            return _audio(value, data)
        return {key: pack(one, data) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [pack(one, data) for one in value]
    raise TypeError(f"cannot pass a {type(value).__name__} to a model")


def pack_options(options, data):
    """As pack(), for options, where an array is numbers and not an image, and bytes are a speaker"""
    options = {key: np.frombuffer(value, np.uint8) if isinstance(value, (bytes, bytearray, memoryview)) else value for key, value in options.items()}
    return {key: _array(value, data) if isinstance(value, np.ndarray) else pack(value, data) for key, value in options.items()}


def dump(value):
    return json.dumps(value, allow_nan=False).encode()


def bytes_of(data):
    return (Bytes * len(data))(*(Bytes(array.ctypes.data, array.nbytes) for array in data))


def text_of(result):
    """The text of a result, which is freed"""
    try:
        return function("result_text")(result).decode("utf-8", "replace")
    finally:
        function("result_free")(result)


def unpack(result):
    """The value of a result, which is freed. Tensors and images become arrays."""

    def array(index, dtype, shape=-1):
        if dtype == "bfloat16":
            raise TypeError("NumPy has no bfloat16")
        data = function("result_data")(result, index)
        out = np.empty(data.size, np.uint8)
        if data.size:
            ctypes.memmove(out.ctypes.data, data.data, data.size)
        return out.view(dtype).reshape(shape)

    def convert(value):
        keys = value.keys()
        if keys == {"$data", "type"}:
            return array(value["$data"], value["type"])
        if keys == {"$tensor", "type", "dims"}:
            return array(value["$tensor"], value["type"], value["dims"])
        if keys == {"width", "height", "channels", "data"} and isinstance(value["data"], np.ndarray):
            shape = (value["height"], value["width"], value["channels"])
            return value["data"].reshape(shape if value["channels"] > 1 else shape[:2])
        return value

    try:
        return json.loads(function("result_text")(result), object_hook=convert)
    finally:
        function("result_free")(result)
