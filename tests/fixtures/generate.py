"""Writes the ONNX fixtures (needs `onnx` and `numpy`): python generate.py

Every graph maps ids (int64 [n]) to rows of the same table w[i][j] = 100 * i + j, of 64 x 32 float32:
  inline.onnx    w is inline, as in most transformers.js repos
  external.onnx  w is in external.onnx_data, at an offset
  subgraph.onnx  w is external and belongs to a branch of an If (as in decoder_model_merged)
  typed.onnx     w is inline as float_data, which cannot be mapped
  scales.onnx    whole numbers that stand for real ones, with the scales in all the places that they can be
  delta.onnx     two gated delta networks as Scans, one of them inside an If, one that is a little different, and a 4 bit product
  tied.graph     token embeddings that also make the logits, 5000 x 64, and a 4 bit product between; an ONNX file with another name, as
                 its data, tied.onnx_data, is only written by the tests
  untied.graph   the same in both branches of an If, as in decoder_model_merged, with weights of their own for the logits, 40 x 5000
  merged.graph   the same, but with logits from the token embeddings, which each branch transposes; it has the data of tied.graph
  context.onnx   nothing but a node that some provider has compiled into context.bin
"""
import os
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

os.chdir(os.path.dirname(os.path.abspath(__file__)))
W = (100 * np.arange(64)[:, None] + np.arange(32)[None]).astype(np.float32)
PAD = 4096


def external(name):
    t = T(name="w", data_type=T.FLOAT, dims=W.shape, data_location=T.EXTERNAL)
    for k, v in ("location", name), ("offset", PAD), ("length", W.nbytes):
        t.external_data.add(key=k, value=str(v))
    with open(name, "wb") as f:
        f.write(b"\xff" * PAD + W.tobytes())
    return t


def save(name, nodes, tensors):
    # The Reshape target is a small initializer: shape inference needs its value inline.
    nodes = [h.make_node("Reshape", ["ids", "flat"], ["i"]), *nodes]
    tensors = [nh.from_array(np.array([-1], np.int64), "flat"), *tensors]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("ids", T.INT64, ["n"])],
                     [h.make_tensor_value_info("y", T.FLOAT, ["n", 32])], tensors)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8, producer_name="fixture")
    with open(name, "wb") as f:
        f.write(m.SerializeToString())


gather = h.make_node("Gather", ["w", "i"], ["y"])
save("inline.onnx", [gather], [nh.from_array(W, "w")])
save("typed.onnx", [gather], [h.make_tensor("w", T.FLOAT, W.shape, W.flatten().tolist())])
save("external.onnx", [gather], [external("external.onnx_data")])

row = lambda n: h.make_tensor_value_info(n, T.FLOAT, None)
then = h.make_graph([h.make_node("Gather", ["w", "i"], ["a"])], "then", [], [row("a")], [external("subgraph.onnx_data")])
other = h.make_graph([h.make_node("Constant", [], ["b"], value=nh.from_array(np.zeros((1, 32), np.float32)))], "else", [], [row("b")])
save("subgraph.onnx", [
    h.make_node("Constant", [], ["zero"], value=nh.from_array(np.array(0, np.int64))),
    h.make_node("ReduceMin", ["ids"], ["low"], keepdims=0),
    h.make_node("GreaterOrEqual", ["low", "zero"], ["cond"]),
    h.make_node("If", ["cond"], ["y"], then_branch=then, else_branch=other),
], [])

def head(name, tied, branches):
    size = 64 if tied else 40
    def outside(name, shape, at):
        t = T(name=name, data_type=T.FLOAT, dims=shape, data_location=T.EXTERNAL)
        for k, v in ("location", "tied.onnx_data"), ("offset", at), ("length", 4 * shape[0] * shape[1]):
            t.external_data.add(key=k, value=str(v))
        return t
    def nodes(p):
        turned = [h.make_node("Transpose", ["words"], [p + "turned"], perm=[1, 0])] if tied else []
        return [h.make_node("Gather", ["words", "ids"], [p + "x"]),
                h.make_node("MatMulNBits", [p + "x", "w", "w_s"], [p + "y"], domain="com.microsoft", K=size, N=size, bits=4, block_size=32), *turned,
                h.make_node("MatMul", [p + "y", p + "turned" if tied else "head"], [p + "z"]), h.make_node("Add", ["bias", p + "z"], [p + "logits"])]
    packed = (np.arange(size * 2 * 16) * 37 % 251).astype(np.uint8).reshape(size, 2, 16)
    tensors = [outside("words", [5000, size], 0), nh.from_array(packed, "w"), nh.from_array(np.full((size, 2), 0.1, np.float32), "w_s"), nh.from_array(np.array([0.5], np.float32), "bias")]
    ins, body = [h.make_tensor_value_info("ids", T.INT64, ["batch", "length"])], nodes("")
    if not tied:
        tensors.append(outside("head", [size, 5000], 4 * 5000 * 64))
    if branches:
        ins.append(h.make_tensor_value_info("yes", T.BOOL, []))
        branch = lambda p: h.make_graph(nodes(p), p, [], [row(p + "logits")])
        body = [h.make_node("If", ["yes"], ["logits"], then_branch=branch("then/"), else_branch=branch("else/"))]
    g = h.make_graph(body, "g", ins, [h.make_tensor_value_info("logits", T.FLOAT, ["batch", "length", 5000])], tensors)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)], ir_version=8, producer_name="fixture")
    with open(name, "wb") as f:
        f.write(m.SerializeToString())


head("tied.graph", True, False)
head("untied.graph", False, True)
head("merged.graph", True, True)

compiled = h.make_node("EPContext", ["ids"], ["y"], domain="com.microsoft", embed_mode=0, ep_cache_context="./context.bin", source="QNN")
save("context.onnx", [compiled], [])
with open("context.bin", "wb") as f:
    f.write(bytes(range(256)) * 20)

scales, nodes, ins, outs = [], [], [], []
for name, kind, scale, zero in ("a", T.UINT16, 0.25, 40000), ("b", T.INT8, 0.5, -3), ("c", T.UINT8, 2.0, None), ("d", T.INT16, 1.5, -300):
    ins.append(h.make_tensor_value_info(name, kind, [2]))
    outs.append(h.make_tensor_value_info(name + "_out", kind, [2]))
    dtype = h.tensor_dtype_to_np_dtype(kind)
    if name == "b":  # as number fields, and as constants
        nodes.append(h.make_node("Constant", [], [name + "_s"], value=h.make_tensor("", T.FLOAT, [], [scale])))
        nodes.append(h.make_node("Constant", [], [name + "_z"], value=h.make_tensor("", kind, [], [zero])))
    else:
        scales.append(nh.from_array(np.array(scale, np.float32), name + "_s"))
        scales.append(nh.from_array(np.array(zero or 0, dtype), name + "_z") if name != "d" else h.make_tensor("d_z", kind, [1], [zero]))
    if name == "d":
        scales[-2] = nh.from_array(np.array([scale], np.float32), "d_s")
    how = [name + "_s"] + ([name + "_z"] if zero is not None or name == "c" else [])
    nodes.append(h.make_node("DequantizeLinear", [name, *(how[:1] if name == "c" else how)], [name + "_real"]))
    nodes.append(h.make_node("Add", [name + "_real", "one"], [name + "_more"]))
    nodes.append(h.make_node("QuantizeLinear", [name + "_more", *how], [name + "_out"]))
ins.append(h.make_tensor_value_info("e", T.UINT8, [2, 2]))  # a scale for each row: not one for the tensor
outs.append(h.make_tensor_value_info("e_out", T.FLOAT, [2, 2]))
scales += [nh.from_array(np.array([1, 2], np.float32), "e_s"), nh.from_array(np.array(1, np.float32), "one")]
nodes.append(h.make_node("DequantizeLinear", ["e", "e_s"], ["e_out"], axis=0))
m = h.make_model(h.make_graph(nodes, "g", ins, outs, scales), opset_imports=[h.make_opsetid("", 21)], ir_version=10, producer_name="fixture")
with open("scales.onnx", "wb") as f:
    f.write(m.SerializeToString())

# As Qwen3.5 has it, with 2 heads, keys of 3 and values of 4. `minus`: y = -S^T q, which is something else.
def delta(name, minus=False):
    one, two = [nh.from_array(np.array([v], np.int64), name + s) for v, s in ((-1, "/one"), (-2, "/two"))]
    n = lambda op, i, o, **k: h.make_node(op, [x if x.endswith("_in") else f"{name}/{x}" for x in i], [f"{name}/{o}"], **k)
    body = [n("Exp", ["g_in"], "e"), n("Unsqueeze", ["e", "one"], "e3"), n("Unsqueeze", ["e3", "one"], "e4"), n("Mul", ["s_in", "e4"], "faded"),
            n("Unsqueeze", ["k_in", "one"], "k"), n("Mul", ["faded", "k"], "sk"), n("ReduceSum", ["sk", "two"], "had", keepdims=0), n("Sub", ["v_in", "had"], "new"),
            n("Unsqueeze", ["b_in", "one"], "b"), n("Mul", ["new", "b"], "change"), n("Unsqueeze", ["change", "two"], "change4"), n("Mul", ["k", "change4"], "kc"),
            n("Add", ["faded", "kc"], "state"), n("Unsqueeze", ["q_in", "one"], "q"), n("Mul", ["state", "q"], "sq"), n("ReduceSum", ["sq", "two"], "y0", keepdims=0)]
    body.append(n("Neg" if minus else "Identity", ["y0"], "y"))
    f = lambda x, s: h.make_tensor_value_info(x, T.FLOAT, s)
    inner = h.make_graph(body, name, [f("s_in", [None, 2, 3, 4]), f("q_in", [None, 2, 3]), f("k_in", [None, 2, 3]), f("v_in", [None, 2, 4]), f("b_in", [None, 2]), f("g_in", [None, 2])],
                         [f(name + "/state", [None, 2, 3, 4]), f(name + "/y", [None, 2, 4])], [one, two])
    return h.make_node("Scan", ["past", "q", "k", "v", "b", "g"], [name + "_state", name + "_y"], body=inner, num_scan_inputs=5, scan_input_axes=[2] * 5, scan_output_axes=[2])


f = lambda x, s: h.make_tensor_value_info(x, T.FLOAT, s)
branch = lambda name: h.make_graph([delta(name)], name, [], [f(name + "_state", None), f(name + "_y", None)])
shapes = {"past": [None, 2, 3, 4], "q": [None, 2, None, 3], "k": [None, 2, None, 3], "v": [None, 2, None, 4], "b": [None, 2, None], "g": [None, 2, None]}
packed = np.arange(8 * 16, dtype=np.uint8).reshape(8, 1, 16) * 37
nodes = [delta("main"), h.make_node("If", ["yes"], ["if_state", "if_y"], then_branch=branch("then"), else_branch=branch("else")), delta("minus", True),
         h.make_node("MatMulNBits", ["x", "w", "w_s"], ["product"], domain="com.microsoft", K=32, N=8, bits=4, block_size=32)]
m = h.make_model(h.make_graph(nodes, "g", [f(k, s) for k, s in shapes.items()] + [h.make_tensor_value_info("yes", T.BOOL, []), f("x", [None, 32])],
                              [f(n + "_" + o, None) for n in ("main", "if", "minus") for o in ("state", "y")] + [f("product", None)],
                              [nh.from_array(packed, "w"), nh.from_array(np.full((8, 1), 0.1, np.float32), "w_s")]),
                 opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)], ir_version=10, producer_name="fixture")
with open("delta.onnx", "wb") as file:
    file.write(m.SerializeToString())
