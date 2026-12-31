"""Writes the graphs here (needs `onnx`): python generate.py

style.onnx has the inputs of Kokoro, and its waveform is the first two numbers of the style and the speed. ctc.onnx is like wav2vec2 with 4 tokens,
and each 4 samples are the logits of a frame.
"""
import os

from onnx import TensorProto as T, checker, helper as h, save

os.chdir(os.path.dirname(os.path.abspath(__file__)))
graph = h.make_graph(
    [
        h.make_node("Slice", ["style", "zero", "two", "one"], ["first"]),
        h.make_node("Unsqueeze", ["speed", "zero"], ["pace"]),
        h.make_node("Concat", ["first", "pace"], ["waveform"], axis=1),
    ],
    "style",
    [h.make_tensor_value_info("input_ids", T.INT64, [1, "tokens"]), h.make_tensor_value_info("style", T.FLOAT, [1, 256]), h.make_tensor_value_info("speed", T.FLOAT, [1])],
    [h.make_tensor_value_info("waveform", T.FLOAT, [1, "samples"])],
    [h.make_tensor(name, T.INT64, [1], [value]) for name, value in (("zero", 0), ("one", 1), ("two", 2))],
)
ctc = h.make_graph(
    [h.make_node("Reshape", ["input_values", "shape"], ["logits"])],
    "ctc",
    [h.make_tensor_value_info("input_values", T.FLOAT, [1, "samples"])],
    [h.make_tensor_value_info("logits", T.FLOAT, [1, "frames", 4])],
    [h.make_tensor("shape", T.INT64, [3], [1, -1, 4])],
)
for name, one in (("style.onnx", graph), ("ctc.onnx", ctc)):
    model = h.make_model(one, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    checker.check_model(model, full_check=True)
    save(model, name)
