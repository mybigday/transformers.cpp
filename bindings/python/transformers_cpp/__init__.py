"""Runs the models of transformers.js natively, with ONNX Runtime or LiteRT.

>>> from transformers_cpp import pipeline
>>> transcribe = pipeline("automatic-speech-recognition", "/models/whisper-tiny.gtuf", dtype="q8")
>>> transcribe("/recordings/one.wav", language="en")["text"]
"""

from ._library import Cancelled, Error
from ._pipelines import AutoCache, Cache, DynamicCache, Model, Pipeline, Runtime, SpeechStream, StaticCache, Stop, pipeline

__all__ = ["AutoCache", "Cache", "Cancelled", "DynamicCache", "Error", "Model", "Pipeline", "Runtime", "SpeechStream", "StaticCache", "Stop", "pipeline"]
