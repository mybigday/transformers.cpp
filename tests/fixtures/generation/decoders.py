"""Writes small decoders that differ only in their cache (needs `onnx` and `numpy`): python decoders.py

They have the same weights and one layer of attention, so all of them give the same logits:
  growing.onnx    returns longer keys and values each time, as most models
  combined.onnx   the same with both in one tensor, as GPT-2
  shared.onnx     GroupQueryAttention, which can add to the same memory
  told.onnx       MultiHeadAttention that is told the length in use, as the decoders that ONNX Runtime's own tools make
  static.onnx     a StaticCache of 24 tokens, written at cache_position by ScatterElements
  fixed.onnx      static.onnx for one sequence and one token at a time, so that all sizes are known, and without ScatterElements: for WebNN
  scatter.onnx    a StaticCache of 24 tokens, written by TensorScatter, with a mask for all of it
  single.onnx     growing, but takes one token at a time
And with other logits:
  state.onnx      growing keys and values, and a sum of all tokens
  turned.onnx     growing, with a rotary embedding whose angles the graph computes
  table.onnx      the same for half of each head, with cosines from a table that is cut to the length of the cache
  sections.onnx   the same with positions in time, height and width, as Qwen2-VL
  causal.onnx     growing, with its mask made in many steps, as models of transformers 4.40 to 4.50 have it
  greater.onnx    the same in few steps
  prefix.onnx     causal.onnx, but the first two tokens see each other
  late.onnx       causal.onnx, but a token of the prompt sees the one after it
  chosen.onnx     greater.onnx, but made with Where, and the first two tokens see each other
  voice.onnx      greater.onnx with vectors before the tokens, so there are more positions than ids, as in Pocket TTS
  uneven.onnx     table.onnx, but both halves of the table are not the same, so it is no rotary embedding
"""
import os
import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper as nh

os.chdir(os.path.dirname(os.path.abspath(__file__)))
VOCAB, HEADS, SIZE, ROOM = 32, 2, 8, 24
WIDTH = HEADS * SIZE
rng = np.random.default_rng(1)
ROTARY = ("turned", "table", "sections", "uneven")
WEIGHTS = {n: rng.normal(0, s, d).astype(np.float32) for n, s, d in [
    ("tokens", 1, (VOCAB, WIDTH)), ("places", 1, (64, WIDTH)), ("wq", .5, (WIDTH, WIDTH)), ("wk", .5, (WIDTH, WIDTH)),
    ("wv", .5, (WIDTH, WIDTH)), ("head", .5, (WIDTH, VOCAB))]}


class Graph:
    def __init__(self):
        self.nodes, self.constants, self.inputs, self.outputs = [], [nh.from_array(v, k) for k, v in WEIGHTS.items()], [], []

    def __call__(self, op, *inputs, out=None, outs=1, domain="", **attributes):
        names = [out] if isinstance(out, str) else out or [f"t{len(self.nodes)}_{i}" for i in range(outs)]
        inputs = [self.constant(i) if isinstance(i, (list, int, float, np.ndarray)) else i for i in inputs]
        self.nodes.append(h.make_node(op, inputs, names, domain=domain, **attributes))
        return names[0] if len(names) == 1 else names

    def constant(self, value):
        name = f"c{len(self.constants)}"
        self.constants.append(nh.from_array(np.array(value, np.float32 if isinstance(value, float) else None), name))
        return name

    def input(self, name, shape, type=T.INT64):
        self.inputs.append(h.make_tensor_value_info(name, type, shape))
        return name

    def output(self, name, shape):
        self.outputs.append(h.make_tensor_value_info(name, T.FLOAT, shape))
        return name


def turn(g, kind, x, positions, total):
    """x * cos + rotate_half(x) * sin, written as the exports of PyTorch do"""
    part = kind in ("table", "uneven")
    size = SIZE // 2 if part else SIZE
    rest = g("Slice", x, [size], [2**31 - 1], [3], [1]) if part else None
    if part:
        x = g("Slice", x, [0], [size], [3], [1])
        angles = np.arange(64)[:, None] * 100.0 ** (-np.arange(0, size, 2) / size)
        angles = np.concatenate([angles, angles * (2 if kind == "uneven" else 1)], -1)
        tables = [g.constant(f(angles).astype(np.float32)) for f in (np.cos, np.sin)]
        cos, sin = (g("Unsqueeze", g("Gather", g("Slice", t, [0], g("Unsqueeze", total, [0]), [0], [1]), positions), [1]) for t in tables)
    else:
        speeds = (100.0 ** (-np.arange(0, size, 2) / size)).astype(np.float32)
        if kind == "sections":
            positions = g("Concat", *(g("Unsqueeze", g("Div", positions, n), [0]) for n in (1, 2, 3)), axis=0)
        angles = g("Mul", g("Unsqueeze", g("Cast", positions, to=T.FLOAT), [-1]), speeds)
        angles = g("Concat", angles, angles, axis=-1)
        cos, sin = (g("Mul", g(f, angles), 1.0) for f in ("Cos", "Sin"))
        if kind == "sections":
            cos, sin = (g("Concat", *(g("Gather", s, i % 3, axis=0) for i, s in enumerate(g("Split", t, [1, 1, 2, 1, 1, 2], outs=6, axis=-1))), axis=-1) for t in (cos, sin))
        cos, sin = (g("Unsqueeze", t, [1]) for t in (cos, sin))
    first, second = g("Slice", x, [0], [size // 2], [3], [1]), g("Slice", x, [size // 2], [2**31 - 1], [3], [1])
    x = g("Add", g("Mul", x, cos), g("Mul", g("Concat", g("Neg", second), first, axis=-1), sin))
    return g("Concat", x, rest, axis=-1) if part else x


MASKS = ("causal", "greater", "prefix", "late", "chosen", "voice")


def added_mask(g, kind, ids, mask, x, k):
    """What is added to the scores: 0 where a token sees another"""
    lowest = float(np.finfo(np.float32).min)
    size = lambda t, axis: g("Gather", g("Shape", t), axis)
    past, length, total = size("past_key_values.0.key", 2), size(x if kind == "voice" else ids, 1), size(mask, 1)
    columns = g("Range", 0, total, 1)
    rows = g("Reshape", g("Range", past, g("Add", past, length), 1), [-1, 1])
    if kind in ("prefix", "chosen"):
        rows = g("Max", rows, 1)
    after = g("Greater", columns, rows)
    if kind == "chosen":
        return g("Unsqueeze", g("Where", after, lowest, 0.0), [0, 1])
    if kind in ("greater", "voice"):
        return g("Mul", g("Unsqueeze", g("Unsqueeze", g("Cast", after, to=T.FLOAT), [0]), [1]), -1e4)
    square = g("ConstantOfShape", g("Concat", g("Unsqueeze", length, [0]), g("Unsqueeze", total, [0]), axis=0), value=nh.from_array(np.array([lowest], np.float32)))
    square = g("Mul", g("Trilu", square, 2 if kind == "late" else 1, upper=1) if kind != "prefix" else square, g("Cast", after, to=T.FLOAT))
    every = lambda t: g("Where", g("Equal", t, [-1] * 4), [1] * 4, t)
    whole = g("Expand", g("Unsqueeze", square, [0, 1]), every(g("Concat", g("Unsqueeze", size(ids, 0), [0]), [1], [-1], [-1], axis=0)))
    first = lambda t, axis: g("Slice", t, [0], g("Unsqueeze", total, [0]), [axis], [1])
    part = first(whole, 3)
    both = g("Add", part, g("Cast", g("Unsqueeze", mask, [1, 2]), to=T.FLOAT))
    new = g("Reshape", g("Expand", g("Where", g("Equal", both, 0.0), lowest, part), g("Shape", part)), g("Shape", both))
    shape = every(g("Shape", both))
    count = lambda axis: g("Range", 0, size(whole, axis), 1)
    places = [g("Reshape", count(0), [-1, 1, 1, 1]), [[[0]]], g("Reshape", count(2), [-1, 1]), first(count(3), 0)]
    places = [np.array(p) if isinstance(p, list) else p for p in places]
    whole = g("ScatterND", whole, g("Concat", *(g("Unsqueeze", g("Expand", p, shape), [-1]) for p in places), axis=-1), new)
    return g("Slice", whole, [0], g("Unsqueeze", size(k, 2), [0]), [3], [1])


def decoder(kind):
    g = Graph()
    count = 1 if kind in ("single", "fixed") else "sequence_length"
    batch = 1 if kind == "fixed" else "batch_size"
    ids = g.input("input_ids", [batch, count])
    static = kind in ("static", "fixed", "scatter")
    if kind in ("static", "fixed"):
        at = g.input("cache_position", [count])
        x = g("Add", g("Gather", "tokens", ids), g("Gather", "places", at))
    elif kind == "told":
        x = g("Add", g("Gather", "tokens", ids), g("Gather", "places", g.input("position_ids", ["batch_size", count])))
    else:
        mask = g.input("attention_mask", ["batch_size", ROOM if kind == "scatter" else "total_sequence_length"])
        if kind == "voice":
            before = g.input("voice", ["batch_size", "voice_length", WIDTH], T.FLOAT)
            count = "all_length"
        positions = g.input("position_ids", ["batch_size", count])
        x = g("Gather", "tokens", ids)
        if kind == "voice":
            x = g("Concat", before, x, axis=1)
        x = g("Add", x, g("Gather", "places", positions))
    q, k, v = (g("MatMul", x, w) for w in ("wq", "wk", "wv"))

    if kind == "shared":
        shape = ["batch_size", HEADS, "past_sequence_length", SIZE]
        past = [g.input(f"past_key_values.0.{n}", shape, T.FLOAT) for n in ("key", "value")]
        present = [g.output(f"present.0.{n}", ["batch_size", HEADS, "total_sequence_length", SIZE]) for n in ("key", "value")]
        last = g("Cast", g("Sub", g("ReduceSum", mask, [1], keepdims=0), 1), to=T.INT32)
        total = g("Cast", g("Gather", g("Shape", mask), 1), to=T.INT32)
        y = g("GroupQueryAttention", q, k, v, *past, last, total, domain="com.microsoft", outs=3, out=["y", *present], num_heads=HEADS, kv_num_heads=HEADS)[0]
    elif kind == "told":
        shape = ["batch_size", HEADS, "max_sequence_length", SIZE]
        past = [g.input(f"past_key_values.0.{n}", shape, T.FLOAT) for n in ("key", "value")]
        present = [g.output(f"present.0.{n}", shape) for n in ("key", "value")]
        y = g("MultiHeadAttention", q, k, v, "", "", "", *past, g.input("past_sequence_length", [1], T.INT32), domain="com.microsoft", out=["y", *present], num_heads=HEADS, unidirectional=1)[0]
    else:
        q, k, v = (g("Transpose", g("Reshape", t, [0, 0, HEADS, SIZE]), perm=[0, 2, 1, 3]) for t in (q, k, v))
        length = g("Gather", g("Shape", x if kind == "voice" else ids), 1)
        if static:
            shape = [batch, HEADS, ROOM, SIZE]
            past = [g.input(f"past_key_values.0.{n}", shape, T.FLOAT) for n in ("key", "value")]
            present = [g.output(f"present.0.{n}", shape) for n in ("key", "value")]
            if kind == "scatter":
                start = g.input("cache_write_indices", ["batch_size"])
                k, v = (g("TensorScatter", p, t, start, out=o, axis=2) for p, t, o in zip(past, (k, v), present))
                start = g("Gather", start, 0)
            elif kind == "fixed": # WebNN of Chrome scatters only to places that are constant, on the CPU
                here = g("Equal", np.arange(ROOM).reshape(-1, 1), at)
                k, v = (g("Where", here, t, p, out=o) for p, t, o in zip(past, (k, v), present))
                start = g("Gather", at, 0)
            else:
                rows = g("Expand", g("Reshape", at, [1, 1, -1, 1]), g("Shape", k))
                k, v = (g("ScatterElements", p, rows, t, out=o, axis=2) for p, t, o in zip(past, (k, v), present))
                start = g("Gather", at, 0)
            total = ROOM
        elif kind == "combined":
            past = g.input("past_0", [2, "batch_size", HEADS, "past_sequence_length", SIZE], T.FLOAT)
            both = g("Concat", past, g("Concat", g("Unsqueeze", k, [0]), g("Unsqueeze", v, [0]), axis=0), out=g.output("present_0", [2, "batch_size", HEADS, "total_sequence_length", SIZE]), axis=3)
            k, v = (g("Gather", both, i, axis=0) for i in (0, 1))
        else:
            shape = ["batch_size", HEADS, "past_sequence_length", SIZE]
            if kind in ROTARY:
                total = g("Gather", g("Shape", mask), 1)
                q, k = (turn(g, kind, t, positions, total) for t in (q, k))
            total_shape = ["batch_size", HEADS, "total_sequence_length", SIZE]
            k, v = (g("Concat", g.input(f"past_key_values.0.{n}", shape, T.FLOAT), t, out=g.output(f"present.0.{n}", total_shape), axis=2) for n, t in (("key", k), ("value", v)))
        if not static:
            total = g("Gather", g("Shape", k), 2)
            start = g("Sub", total, length)
        # A token sees those that are not after it, and not padding.
        if kind not in MASKS:
            columns = g("Range", 0, total, 1)
            rows = g("Unsqueeze", g("Range", start, g("Add", start, length), 1), [1])
            sees = g("LessOrEqual", columns, rows)
            if kind not in ("static", "fixed"):
                sees = g("And", sees, g("Unsqueeze", g("Cast", mask, to=T.BOOL), [1, 2]))
        scores = g("Div", g("MatMul", q, g("Transpose", k, perm=[0, 1, 3, 2])), float(np.sqrt(SIZE)))
        scores = g("Add", scores, added_mask(g, kind, ids, mask, x, k)) if kind in MASKS else g("Where", sees, scores, -1e9)
        weights = g("Softmax", scores, axis=-1)
        y = g("Reshape", g("Transpose", g("MatMul", weights, v), perm=[0, 2, 1, 3]), [0, 0, WIDTH])
    if kind == "state":
        past = g.input("past_recurrent.0", ["batch_size", WIDTH], T.FLOAT)
        sums = g("Add", g("CumSum", x, 1), g("Unsqueeze", past, [1]))
        g("Gather", sums, -1, out=g.output("present_recurrent.0", ["batch_size", WIDTH]), axis=1)
        y = g("Add", y, g("Mul", sums, 0.1))
    g("MatMul", g("Add", x, y), "head", out=g.output("logits", [batch, count, VOCAB]))

    model = h.make_model(h.make_graph(g.nodes, kind, g.inputs, g.outputs, g.constants), ir_version=11 if kind == "scatter" else 8, producer_name="fixture",
                         opset_imports=[h.make_opsetid("", 24 if kind == "scatter" else 17), h.make_opsetid("com.microsoft", 1)])
    if kind not in ("shared", "told"):
        checker.check_model(model)
    with open(f"{kind}.onnx", "wb") as f:
        f.write(model.SerializeToString())


for kind in ("growing", "combined", "shared", "told", "static", "fixed", "scatter", "single", "state", *ROTARY, *MASKS):
    decoder(kind)
