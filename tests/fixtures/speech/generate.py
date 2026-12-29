"""Writes style.onnx (needs `onnx`): python generate.py. It has the inputs of Kokoro, and its waveform is the first two numbers of the style and the speed."""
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
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
checker.check_model(model, full_check=True)
save(model, "style.onnx")
