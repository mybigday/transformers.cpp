"""Writes small repos with a .tflite graph, and what their pipelines must give:

    python generate.py        needs ai-edge-litert, flatbuffers and numpy

text/       a classifier of 8 tokens, whose batch is left open
image/      a classifier with quantized inputs (NHWC) and outputs
decoder/    a language model of 12 tokens without a cache, in which each word leads to the next
flex/       needs an operator of TensorFlow, so it cannot run
"""
import json
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S

OUT = Path(__file__).parent
WORDS = "zero one two three four five six [PAD] [END]".split()
random = np.random.default_rng(5)
TYPES = {np.dtype(np.float32): S.TensorType.FLOAT32, np.dtype(np.int32): S.TensorType.INT32, np.dtype(np.uint8): S.TensorType.UINT8, np.dtype(np.int8): S.TensorType.INT8}


class Graph:
    def __init__(self):
        self.m, self.g, self.codes = S.ModelT(), S.SubGraphT(), {}
        self.m.version, self.m.description, self.m.buffers, self.m.operatorCodes = 3, "tiny", [S.BufferT()], []
        self.g.name, self.g.tensors, self.g.operators = "main", [], []

    def tensor(self, name, shape, dtype=np.float32, value=None, scale=None, open_batch=False):
        t = S.TensorT()
        t.name, t.shape, t.type, t.buffer = name, list(shape), TYPES[np.dtype(dtype)], 0
        if open_batch:
            t.shapeSignature = [-1, *shape[1:]]
        if scale:
            t.quantization = S.QuantizationParametersT()
            t.quantization.scale, t.quantization.zeroPoint = [scale[0]], [scale[1]]
        if value is not None:
            b = S.BufferT()
            b.data = np.frombuffer(np.asarray(value, dtype).tobytes(), np.uint8)
            self.m.buffers.append(b)
            t.buffer = len(self.m.buffers) - 1
        self.g.tensors.append(t)
        return len(self.g.tensors) - 1

    def constant(self, value, dtype=np.int32):
        value = np.asarray(value, dtype)
        return self.tensor(f"c{len(self.g.tensors)}", value.shape, dtype, value)

    def op(self, name, inputs, output, options=None, **fields):
        if name not in self.codes:
            self.codes[name] = len(self.m.operatorCodes)
            c = S.OperatorCodeT()
            c.builtinCode, c.version = getattr(S.BuiltinOperator, name, S.BuiltinOperator.CUSTOM), 1
            c.deprecatedBuiltinCode = min(c.builtinCode, 127)
            if c.builtinCode == S.BuiltinOperator.CUSTOM:
                c.customCode = name
            self.m.operatorCodes.append(c)
        o = S.OperatorT()
        o.opcodeIndex, o.inputs, o.outputs = self.codes[name], inputs, [output]
        if options:
            o.builtinOptions, o.builtinOptionsType = getattr(S, options + "T")(), getattr(S.BuiltinOptions, options)
            for k, v in fields.items():
                setattr(o.builtinOptions, k, v)
        self.g.operators.append(o)
        return output

    def save(self, directory, inputs, output, **files):
        self.g.inputs, self.g.outputs, self.m.subgraphs = inputs, [output], [self.g]
        b = flatbuffers.Builder(1024)
        b.Finish(self.m.Pack(b), b"TFL3")
        (OUT / directory).mkdir(exist_ok=True)
        (OUT / directory / "model.tflite").write_bytes(bytes(b.Output()))
        for name, value in files.items():
            (OUT / directory / f"{name}.json").write_text(json.dumps(value) + "\n")


def tokenizer(end):
    added = [{"id": i, "content": WORDS[i], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True} for i in (7, 8)]
    post = {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[END]", "type_id": 0}}], "pair": [],
            "special_tokens": {"[END]": {"id": "[END]", "ids": [8], "tokens": ["[END]"]}}}
    return {"added_tokens": added, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": post if end else None,
            "model": {"type": "WordLevel", "unk_token": "zero", "vocab": {w: i for i, w in enumerate(WORDS)}}}


def softmax(x):
    x = np.exp(x - x.max())
    return x / x.sum()


def gather(g, table, tokens, shape):
    return g.op("GATHER", [g.constant(table, np.float32), tokens], g.tensor("states", shape), "GatherOptions", axis=0, batchDims=0)


expected = {}

# The sum of a row for each token that the mask has
rows = random.normal(size=(len(WORDS), 3)).astype(np.float32)
g = Graph()
tokens, mask = (g.tensor(name, [1, 8], np.int32, open_batch=True) for name in ("args_0", "args_1"))
x = gather(g, rows, tokens, [1, 8, 3])
m = g.op("CAST", [mask], g.tensor("floats", [1, 8]), "CastOptions", inDataType=S.TensorType.INT32, outDataType=S.TensorType.FLOAT32)
m = g.op("RESHAPE", [m, g.constant([-1, 8, 1])], g.tensor("mask", [1, 8, 1]), "ReshapeOptions", newShape=[-1, 8, 1])
x = g.op("MUL", [x, m], g.tensor("masked", [1, 8, 3]), "MulOptions")
y = g.op("SUM", [x, g.constant([1])], g.tensor("output_0", [1, 3], open_batch=True), "ReducerOptions", keepDims=False)
labels = {"0": "bad", "1": "fair", "2": "good"}
g.save("text", [tokens, mask], y, config={"model_type": "bert", "architectures": ["BertForSequenceClassification"], "pad_token_id": 7, "id2label": labels}, tokenizer=tokenizer(True), tokenizer_config={"pad_token": "[PAD]"})
expected["text"] = {text: [float(v) for v in softmax(rows[[WORDS.index(w) for w in text.split()] + [8]].sum(0))] for text in ("one two three", "six")}

# How much there is of each color
g = Graph()
scale_in, scale_out = (1 / 255, 0), (1 / 64, -100)
pixels = g.tensor("inputs", [1, 6, 5, 3], np.uint8, scale=scale_in)
x = g.op("DEQUANTIZE", [pixels], g.tensor("floats", [1, 6, 5, 3]))
x = g.op("MEAN", [x, g.constant([1, 2])], g.tensor("mean", [1, 3]), "ReducerOptions", keepDims=False)
y = g.op("QUANTIZE", [x], g.tensor("Identity", [1, 3], np.int8, scale=scale_out))
g.save("image", [pixels], y, config={"model_type": "vit", "architectures": ["ViTForImageClassification"], "id2label": {"0": "red", "1": "green", "2": "blue"}},
       preprocessor_config={"image_processor_type": "ViTImageProcessor", "do_resize": True, "size": {"height": 6, "width": 5}, "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": False})
color = np.array([255, 51, 102])
expected["image"] = {"color": color.tolist(), "scores": [float(v) for v in softmax(np.round(color / 255 / scale_out[0]) * scale_out[0])]}

# After "six" comes the end.
follows = np.full((len(WORDS), len(WORDS)), -4, np.float32)
for i, word in enumerate(WORDS):
    follows[i, 8 if i >= 6 else i + 1] = 4
g = Graph()
tokens = g.tensor("args_0", [1, 12], np.int32)
y = gather(g, follows, tokens, [1, 12, len(WORDS)])
g.save("decoder", [tokens], y, config={"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "vocab_size": len(WORDS), "eos_token_id": 8, "pad_token_id": 7}, tokenizer=tokenizer(False))
expected["decoder"] = {"one two": " ".join(WORDS[3:7])}

g = Graph()
x = g.tensor("args_0", [1, 8], np.int32)
g.save("flex", [x], g.op("FlexErf", [x], g.tensor("output_0", [1, 3])), config={"model_type": "bert", "architectures": ["BertForSequenceClassification"]}, tokenizer=tokenizer(True))

(OUT / "expected.json").write_text(json.dumps(expected) + "\n")
