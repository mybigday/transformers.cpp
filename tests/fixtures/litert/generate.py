"""Writes the small LiteRT models of the tests, with the logits that they must give:

    python generate.py        needs ai-edge-litert, flatbuffers and numpy

tiny.litertlm has a decoder of one layer in the way that LiteRT-LM has them: the signatures decode, prefill_4 and prefill_16,
a cache with transposed values whose length is left open (a prime number), and weights apart from the graph.

tiny_embedder.litertlm is the same but in the way of Gemma 4: graphs of their own embed one token each time, the decoder uses
the weights of one of them, and the tokenizer is a SentencePiece model.

tiny_npu.litertlm is that one in the way of files for NPUs: signatures for two lengths of the cache, which only return what is new
in it, and a graph of its own for the masks and positions. Its logits are the same.

tiny_dispatch.tflite has only the operator of a compiled file, and nothing that could run it.
"""
import json, struct, zlib
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S

OUT = Path(__file__).parent
VOCABULARY, SIZE, OPEN, POSITIONS = 24, 8, 1201, 64

random = np.random.default_rng(7)
EMBED = random.normal(size=(VOCABULARY, SIZE)).astype(np.float32)
LAYER = np.random.default_rng(8).normal(size=(VOCABULARY, SIZE)).astype(np.float32)
PLACE = (random.normal(size=(POSITIONS, SIZE)) * 0.5).astype(np.float32)  # they repeat after that
NPU_LENGTHS = 16, 32


def model(kind="tokens"):
    """kind: "tokens" or "embeddings", which the decoder takes, "npu" or "aux", or the table of a graph that embeds."""
    out = S.ModelT()
    out.version, out.description = 3, "tiny"
    out.buffers = [S.BufferT()]
    out.operatorCodes, out.subgraphs, out.signatureDefs = [], [], []
    codes, weights = {}, bytearray()
    names = ["", "tflite_weights"] + (["tflite_weights:tf_lite_embedder"] if kind in ("embeddings", "npu") else [])
    out.externalBufferGroups, out.externalBuffers = [S.ExternalBufferGroupT() for _ in names], []
    for group, name in zip(out.externalBufferGroups, names):
        group.name = name

    def code(name):
        if name not in codes:
            codes[name] = len(out.operatorCodes)
            c = S.OperatorCodeT()
            c.builtinCode = getattr(S.BuiltinOperator, name)
            c.deprecatedBuiltinCode = min(c.builtinCode, 127)
            c.version = {"BATCH_MATMUL": 1, "DYNAMIC_UPDATE_SLICE": 1}.get(name, 1)
            out.operatorCodes.append(c)
        return codes[name]

    def buffer(data):
        b = S.BufferT()
        b.data = np.frombuffer(data, np.uint8)
        out.buffers.append(b)
        return len(out.buffers) - 1

    shared = {}

    def constant_buffer(name, value):
        if name in shared:
            return shared[name]
        if value.dtype == np.float32:
            b = S.ExternalBufferT()
            b.id, b.length = 2**31 + len(out.externalBuffers), value.nbytes
            if name == "embed" and kind in ("embeddings", "npu"):
                b.group, b.offset = 2, 0
            else:
                b.group, b.offset = 1, len(weights)
                weights.extend(value.tobytes())
                weights.extend(bytes(-len(weights) % 64))
            out.externalBuffers.append(b)
            shared[name] = ("external", b.id)
        else:
            shared[name] = ("inline", buffer(value.tobytes()))
        return shared[name]

    def signature(key, n, logits=False, length=OPEN):
        g = S.SubGraphT()
        g.name, g.tensors, g.operators = key, [], []
        types = {np.dtype(np.float32): S.TensorType.FLOAT32, np.dtype(np.int32): S.TensorType.INT32, np.dtype(bool): S.TensorType.BOOL}

        def tensor(name, shape, dtype=np.float32):
            t = S.TensorT()
            t.name, t.shape, t.type, t.buffer = name, list(shape), types[np.dtype(dtype)], 0
            g.tensors.append(t)
            return len(g.tensors) - 1

        def constant(name, value):
            value = np.asarray(value)
            i = tensor(name, value.shape, value.dtype)
            kind, number = constant_buffer(name, value)
            if kind == "external":
                g.tensors[i].externalBuffer = number
            else:
                g.tensors[i].buffer = number
            return i

        def op(name, inputs, shape, dtype=np.float32, options=None, **fields):
            o = S.OperatorT()
            o.opcodeIndex, o.inputs = code(name), inputs
            to = tensor(f"{name.lower()}_{len(g.operators)}", shape, dtype)
            o.outputs = [to]
            if options:
                o.builtinOptions = getattr(S, options + "T")()
                o.builtinOptionsType = getattr(S.BuiltinOptions, options)
                for k, v in fields.items():
                    setattr(o.builtinOptions, k, v)
            g.operators.append(o)
            return to

        i32 = lambda name, v: constant(name, np.array(v, np.int32))
        if not isinstance(kind, str):
            token = tensor("token_ids", [1, 1], np.int32)
            x = op("GATHER", [constant("embed", kind[0]), token], [1, 1, SIZE], options="GatherOptions", axis=0, batchDims=0)
            if len(kind[1]) == 4:
                x = op("RESHAPE", [x, i32("shape", kind[1])], kind[1], options="ReshapeOptions", newShape=kind[1])
            return finish(g, key, [("token_ids", token)], [("embeddings", x)])
        if kind == "aux" and "rope" in key:
            places = tensor("input_pos", [n], np.int32)
            p = op("GATHER", [constant("place", PLACE), places], [n, SIZE], options="GatherOptions", axis=0, batchDims=0)
            p = op("RESHAPE", [p, i32(f"rope_{n}", [n, 1, SIZE])], [n, 1, SIZE], options="ReshapeOptions", newShape=[n, 1, SIZE])
            return finish(g, key, [("input_pos", places)], [("pos_emb_cos", p)])
        if kind == "aux":
            step, ids = tensor("time_step", [], np.int32), tensor("input_tokens", [1, n], np.int32)
            seen = op("LESS", [i32(f"range_{length}", np.arange(length).reshape(1, 1, 1, length)), step], [1, 1, 1, length], bool)
            seen = op("CAST", [seen], [1, 1, 1, length], options="CastOptions", inDataType=S.TensorType.BOOL, outDataType=S.TensorType.FLOAT32)
            seen = op("MUL", [seen, op("CAST", [i32(f"ones_{n}", np.ones((1, 1, n, 1)))], [1, 1, n, 1], options="CastOptions", inDataType=S.TensorType.INT32, outDataType=S.TensorType.FLOAT32)], [1, 1, n, length], options="MulOptions")
            own = constant(f"own_{n}", np.tril(np.ones((1, 1, n, n), np.int32)))
            own = op("CAST", [own], [1, 1, n, n], options="CastOptions", inDataType=S.TensorType.INT32, outDataType=S.TensorType.FLOAT32)
            m = op("CONCATENATION", [seen, own], [1, 1, n, length + n], options="ConcatenationOptions", axis=3)
            m = op("CAST", [m], [1, 1, n, length + n], bool, options="CastOptions", inDataType=S.TensorType.FLOAT32, outDataType=S.TensorType.BOOL)
            m = op("LOGICAL_NOT", [m], [1, 1, n, length + n], bool)
            m = op("CAST", [m], [1, 1, n, length + n], options="CastOptions", inDataType=S.TensorType.BOOL, outDataType=S.TensorType.FLOAT32)
            hidden = op("CAST", [i32("hidden", -10000)], [], options="CastOptions", inDataType=S.TensorType.INT32, outDataType=S.TensorType.FLOAT32)
            m = op("MUL", [m, hidden], [1, 1, n, length + n], options="MulOptions")
            return finish(g, key, [("time_step", step), ("input_tokens", ids)], [("mask_global", m)])
        if kind == "npu":
            return npu(g, key, n, logits, length, tensor, constant, op, i32)
        if kind == "tokens":
            tokens = tensor("tokens", [1, n], np.int32)
        else:
            tokens, layer, used = tensor("embeddings", [1, n, SIZE]), tensor("per_layer_embeddings", [1, n, 1, SIZE]), tensor("param_tensor", [1, 1, 1, 7], np.int32)
        places = tensor("input_pos", [n], np.int32)
        mask = tensor("mask", [1, 1, n, OPEN])
        k, v = tensor("kv_cache_k_0", [1, 1, OPEN, SIZE]), tensor("kv_cache_v_0", [1, 1, SIZE, OPEN])
        embed = constant("embed", EMBED)
        if kind == "tokens":
            x = op("GATHER", [embed, tokens], [1, n, SIZE], options="GatherOptions", axis=0, batchDims=0)
        else:
            x = op("RESHAPE", [layer, i32(f"layer_{n}", [1, n, SIZE])], [1, n, SIZE], options="ReshapeOptions", newShape=[1, n, SIZE])
            x = op("ADD", [x, tokens], [1, n, SIZE], options="AddOptions")
        p = op("GATHER", [constant("place", np.tile(PLACE, (20, 1))), places], [n, SIZE], options="GatherOptions", axis=0, batchDims=0)
        x = op("ADD", [x, p], [1, n, SIZE], options="AddOptions")
        x = op("RESHAPE", [x, i32(f"shape_{n}", [1, 1, n, SIZE])], [1, 1, n, SIZE], options="ReshapeOptions", newShape=[1, 1, n, SIZE])
        if kind == "tokens":
            first = op("SLICE", [places, i32("zero", [0]), i32("one", [1])], [1], np.int32, options="SliceOptions")
        else:
            first = op("SLICE", [used, i32("zeros", [0] * 4), i32("ones", [1] * 4)], [1, 1, 1, 1], np.int32, options="SliceOptions")
            first = op("RESHAPE", [first, i32("one", [1])], [1], np.int32, options="ReshapeOptions", newShape=[1])
        at_k = op("PAD", [first, i32("before_k", [[2, 1]])], [4], np.int32, options="PadOptions")
        at_v = op("PAD", [first, i32("before_v", [[3, 0]])], [4], np.int32, options="PadOptions")
        turned = op("TRANSPOSE", [x, i32("turn", [0, 1, 3, 2])], [1, 1, SIZE, n], options="TransposeOptions")
        new_k = op("DYNAMIC_UPDATE_SLICE", [k, x, at_k], [1, 1, OPEN, SIZE])
        new_v = op("DYNAMIC_UPDATE_SLICE", [v, turned, at_v], [1, 1, SIZE, OPEN])
        s = op("BATCH_MATMUL", [x, new_k], [1, 1, n, OPEN], options="BatchMatMulOptions", adjX=False, adjY=True)
        s = op("RESHAPE", [s, i32(f"open_{n}", [1, 1, n, OPEN])], [1, 1, n, OPEN], options="ReshapeOptions", newShape=[1, 1, n, OPEN])
        s = op("ADD", [s, mask], [1, 1, n, OPEN], options="AddOptions")
        s = op("SOFTMAX", [s], [1, 1, n, OPEN], options="SoftmaxOptions", beta=1.0)
        y = op("BATCH_MATMUL", [s, new_v], [1, 1, n, SIZE], options="BatchMatMulOptions", adjX=False, adjY=True)
        outputs = [("kv_cache_k_0", new_k), ("kv_cache_v_0", new_v)]
        if logits:
            y = op("RESHAPE", [y, i32(f"flat_{n}", [n, SIZE])], [n, SIZE], options="ReshapeOptions", newShape=[n, SIZE])
            y = op("FULLY_CONNECTED", [y, embed, -1], [n, VOCABULARY], options="FullyConnectedOptions")
            y = op("RESHAPE", [y, i32(f"logits_{n}", [1, n, VOCABULARY])], [1, n, VOCABULARY], options="ReshapeOptions", newShape=[1, n, VOCABULARY])
            outputs.append(("logits", y))
        inputs = [("input_pos", places), ("mask", mask), ("kv_cache_k_0", k), ("kv_cache_v_0", v)]
        inputs += [("tokens", tokens)] if kind == "tokens" else [("embeddings", tokens), ("per_layer_embeddings", layer), ("param_tensor", used)]
        finish(g, key, inputs, outputs)

    def npu(g, key, n, logits, length, tensor, constant, op, i32):
        """The layer with only the new tokens as an output. The keys are transposed, as those of Gemma 4 are."""
        reshape = lambda x, name, shape: op("RESHAPE", [x, i32(name, shape)], shape, options="ReshapeOptions", newShape=shape)
        tokens, layer = tensor("embeddings", [1, n, SIZE]), tensor("per_layer_embeddings", [1, n, 1, SIZE])
        mask, places = tensor("mask_global", [1, 1, n, length + n]), tensor("pos_emb_cos", [1, n, 1, SIZE])
        k, v = tensor("kv_cache_k_0", [1, 1, SIZE, length]), tensor("kv_cache_v_0", [1, 1, length, SIZE])
        x = op("ADD", [reshape(layer, f"layer_{n}", [1, n, SIZE]), tokens], [1, n, SIZE], options="AddOptions")
        x = op("ADD", [x, reshape(places, f"layer_{n}", [1, n, SIZE])], [1, n, SIZE], options="AddOptions")
        x = reshape(x, f"shape_{n}", [1, 1, n, SIZE])
        turned = op("TRANSPOSE", [x, i32("turn", [0, 1, 3, 2])], [1, 1, SIZE, n], options="TransposeOptions")
        all_k = op("CONCATENATION", [k, turned], [1, 1, SIZE, length + n], options="ConcatenationOptions", axis=3)
        all_v = op("CONCATENATION", [v, x], [1, 1, length + n, SIZE], options="ConcatenationOptions", axis=2)
        s = op("BATCH_MATMUL", [x, all_k], [1, 1, n, length + n], options="BatchMatMulOptions", adjX=False, adjY=False)
        s = op("ADD", [s, mask], [1, 1, n, length + n], options="AddOptions")
        s = op("SOFTMAX", [s], [1, 1, n, length + n], options="SoftmaxOptions", beta=1.0)
        y = op("BATCH_MATMUL", [s, all_v], [1, 1, n, SIZE], options="BatchMatMulOptions", adjX=False, adjY=False)
        outputs = [("kv_slice_k_0", turned), ("kv_slice_v_0", x)]
        if logits:
            y = op("FULLY_CONNECTED", [reshape(y, f"flat_{n}", [n, SIZE]), constant("embed", EMBED), -1], [n, VOCABULARY], options="FullyConnectedOptions")
            outputs.append(("logits", reshape(y, f"logits_{n}", [1, n, VOCABULARY])))
        finish(g, key, [("embeddings", tokens), ("per_layer_embeddings", layer), ("mask_global", mask), ("pos_emb_cos", places), ("kv_cache_k_0", k), ("kv_cache_v_0", v)], outputs)

    def finish(g, key, inputs, outputs):
        g.inputs, g.outputs = [i for _, i in inputs], [i for _, i in outputs]

        def maps(pairs):
            all_ = []
            for name, i in pairs:
                m = S.TensorMapT()
                m.name, m.tensorIndex = name, i
                all_.append(m)
            return all_

        d = S.SignatureDefT()
        d.signatureKey, d.inputs, d.outputs, d.subgraphIndex = key, maps(inputs), maps(outputs), len(out.subgraphs)
        out.subgraphs.append(g)
        out.signatureDefs.append(d)

    if kind == "npu":
        for length in NPU_LENGTHS:
            signature(f"decode_cache_{length}", 1, True, length)
            signature(f"prefill_4_cache_{length}", 4, length=length)
    elif kind == "aux":
        for step, n in (("decode{}", 1), ("prefill{}_4", 4)):
            signature(step.format("_rope"), n)
            for length in NPU_LENGTHS:
                signature(step.format("_mask") + f"_cache_{length}", n, length=length)
    elif isinstance(kind, str):
        signature("decode", 1, True)
        signature("prefill_4", 4)
        signature("prefill_16", 16)
    else:
        signature("embedder", 1)
    b = flatbuffers.Builder(1 << 16)
    b.Finish(out.Pack(b), b"TFL3")
    return bytes(b.Output()), bytes(weights)


def dispatch():
    """A graph of one operator, as files that are compiled for an NPU have them. Its options have the number 1201, and a constant 1303."""
    out = S.ModelT()
    out.version, out.description = 3, "tiny"
    constant, code, op, g, d = S.BufferT(), S.OperatorCodeT(), S.OperatorT(), S.SubGraphT(), S.SignatureDefT()
    constant.data = np.frombuffer(struct.pack("<f", 1303), np.uint8)
    out.buffers = [S.BufferT(), constant]
    code.builtinCode, code.deprecatedBuiltinCode, code.customCode, code.version = S.BuiltinOperator.CUSTOM, S.BuiltinOperator.CUSTOM, "DISPATCH_OP", 1
    op.opcodeIndex, op.inputs, op.outputs, op.customOptions = 0, [0, 1], [2], np.frombuffer(struct.pack("<i", 1201), np.uint8)
    g.name, g.tensors, g.inputs, g.outputs, g.operators = "decode", [], [0], [2], [op]
    for name, b in (("x", 0), ("c", 1), ("y", 0)):
        t = S.TensorT()
        t.name, t.shape, t.type, t.buffer = name, [1], S.TensorType.FLOAT32, b
        g.tensors.append(t)
    maps = [S.TensorMapT(), S.TensorMapT()]
    maps[0].name, maps[0].tensorIndex, maps[1].name, maps[1].tensorIndex = "x", 0, "y", 2
    d.signatureKey, d.inputs, d.outputs, d.subgraphIndex = "decode", maps[:1], maps[1:], 0
    out.operatorCodes, out.subgraphs, out.signatureDefs = [code], [g], [d]
    b = flatbuffers.Builder(1024)
    b.Finish(out.Pack(b), b"TFL3")
    return bytes(b.Output())


def logits(ids, layers):
    x = EMBED[ids] + PLACE[np.arange(len(ids)) % POSITIONS] + (LAYER[ids] if layers else 0)
    s = x @ x.T
    s[np.triu_indices(len(ids), 1)] = -np.inf
    s = np.exp(s - s.max(1, keepdims=True))
    return (s / s.sum(1, keepdims=True) @ x @ EMBED.T)[-1]


def field(number, value):  # of a protobuf message
    if isinstance(value, int):
        return bytes([number << 3]) + varint(value)
    if isinstance(value, float):
        return bytes([number << 3 | 5]) + struct.pack("<f", value)
    value = value.encode() if isinstance(value, str) else value
    return bytes([number << 3 | 2]) + varint(len(value)) + value


def varint(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out + bytes([n]))


def container(sections):
    """The file of LiteRT-LM. `sections` has (type, model_type, bytes)."""
    align = 16384
    b = flatbuffers.Builder(1024)

    def table(fields):
        b.StartObject(max(fields) + 1)
        for slot, (kind, value) in fields.items():
            if kind == "ref":
                b.PrependUOffsetTRelativeSlot(slot, value, 0)
            elif kind == "u64":
                b.PrependUint64Slot(slot, value, 0)
            else:
                b.PrependUint8Slot(slot, value, 0)
        return b.EndObject()

    def vector(items):
        b.StartVector(4, len(items), 4)
        for i in reversed(items):
            b.PrependUOffsetTRelative(i)
        return b.EndVector()

    body, tables = bytearray(), []
    for type_, name, data in sections:
        body.extend(bytes(-len(body) % align))
        begin = align + len(body)
        body.extend(data)
        items = []
        if name:
            value = table({0: ("ref", b.CreateString(name))})
            items.append(table({0: ("ref", b.CreateString("model_type")), 1: ("u8", 9), 2: ("ref", value)}))
        tables.append(table({0: ("ref", vector(items)), 1: ("u64", begin), 2: ("u64", begin + len(data)), 3: ("u8", type_)}))
    b.Finish(table({1: ("ref", table({0: ("ref", vector(tables))}))}))
    header = bytes(b.Output())
    head = b"LITERTLM" + struct.pack("<IIIIQ", 1, 5, 0, 0, 32 + len(header)) + header
    assert len(head) <= align
    return head + bytes(align - len(head)) + bytes(body)


def tokenizer():
    words = [chr(ord("a") + i) for i in range(VOCABULARY - 2)] + ["<s>", "<end>"]
    added = [{"id": i, "content": words[i], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True} for i in (22, 23)]
    return json.dumps({"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None, "pre_tokenizer": None, "post_processor": None, "decoder": None,
                       "model": {"type": "WordLevel", "vocab": {w: i for i, w in enumerate(words)}, "unk_token": "a"}}).encode()


def sentencepiece():
    """Of the type BPE: the pieces, their scores and types, and that it does not change the text."""
    pieces = [("<unk>", 0, 2), ("<bos>", 0, 3), ("<|end|>", 0, 4), ("\n", 0, 4), ("\n\n", 0, 4), ("\n\n\n", 0, 4), ("<b>", 0, 4), ("<0xC3>", 0, 6), ("<0xA9>", 0, 6),
              ("ab", -1, 1), ("▁a", -2, 1), ("▁ab", -3, 1), ("abab", -4, 1)] + [(c, -10 - i, 1) for i, c in enumerate("▁abcdefghij")]
    assert len(pieces) == VOCABULARY
    return (b"".join(field(1, field(1, p) + field(2, float(s)) + (field(3, t) if t != 1 else b"")) for p, s, t in pieces)
            + field(2, field(3, 2) + field(4, VOCABULARY)) + field(3, field(1, "identity") + field(3, 0) + field(4, 0)))


if __name__ == "__main__":
    (OUT / "tiny_dispatch.tflite").write_bytes(dispatch())
    graph, weights = model()
    text = tokenizer()
    metadata = (field(1, field(1, field(1, bytes([22])))) + field(2, field(2, "<end>")) + field(2, field(1, field(1, bytes([5]))))
                + field(3, field(1, field(1, "<u>") + field(2, "</u>\n")) + field(2, field(1, "<m>") + field(2, "</m>\n")))
                + field(4, field(1, 2) + field(2, 20) + field(3, 0.5) + field(4, 0.75)) + field(5, 32) + field(6, field(5, b"")))
    (OUT / "tiny.litertlm").write_bytes(container([
        (5, "", metadata), (6, "", struct.pack("<Q", len(text)) + zlib.compress(text, 9)), (3, "tf_lite_prefill_decode", graph), (7, "tf_lite_prefill_decode", weights),
    ]))
    ids = [int(i) for i in random.integers(0, VOCABULARY, 23)]
    for name, layers in (("tiny", False), ("tiny_embedder", True)):
        whole = {str(n): [float(x) for x in logits(ids[:n], layers)] for n in (1, 2, 5, 17, 23)}
        (OUT / f"{name}.json").write_text(json.dumps({"ids": ids, "logits": whole}))

    parts = {"prefill_decode": model("embeddings"), "embedder": model((EMBED, [1, 1, SIZE])), "per_layer_embedder": model((LAYER, [1, 1, 1, SIZE]))}
    metadata = field(1, field(1, field(1, bytes([1])))) + field(2, field(1, field(1, bytes([2])))) + field(6, field(8, b"")) + field(7, "{% for m in messages %}{{ m['content'] }}{% endfor %}")
    for file, more in (("tiny_embedder", {}), ("tiny_npu", {"prefill_decode": model("npu"), "aux": model("aux")})):
        (OUT / f"{file}.litertlm").write_bytes(container(
            [(5, "", metadata), (4, "", sentencepiece())] + [(t, "tf_lite_" + name, part[t == 7]) for t in (3, 7) for name, part in {**parts, **more}.items() if part[t == 7]]))
