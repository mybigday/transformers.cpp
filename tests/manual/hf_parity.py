#!/usr/bin/env python3
"""Compares the pipelines with those of Hugging Face transformers, which run the same ONNX graphs here:

  python hf_parity.py <build/tests/run_pipeline> <directory of the models> [part of a name...]

Needs transformers, onnxruntime, torch, numpy and pillow. TFCPP_ORT_LIBRARY is that of run_pipeline. The checks of image
tasks use the pictures in the directory TFCPP_TEST_IMAGES, and those of audio tasks the 16-bit WAV files in
TFCPP_TEST_AUDIO.
"""
import atexit, glob, json, os, shutil, subprocess, sys, tempfile, wave

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoFeatureExtractor, AutoImageProcessor, AutoTokenizer, GenerationConfig, GenerationMixin, PreTrainedModel, PreTrainedTokenizerFast, pipeline
from transformers.modeling_outputs import Seq2SeqLMOutput
from transformers.pipelines import audio_classification as audio_classification_pipeline
from transformers.utils import ModelOutput

RUN, MODELS, *WANTED = sys.argv[1:]
audio_classification_pipeline.is_torchcodec_available = lambda: False  # samples are given, and it may not load
FILES = {"q8": "_quantized", "fp32": ""}


class Graph(PreTrainedModel):
    """An ONNX graph in the place of a PyTorch model."""

    def __init__(self, path, dtype, graph="model"):
        super().__init__(AutoConfig.from_pretrained(path))
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.main_input_name = "pixel_values"
        self.session = ort.InferenceSession(f"{path}/onnx/{graph}{FILES[dtype]}.onnx")
        self.names = [i.name for i in self.session.get_inputs()]

    def forward(self, **kwargs):
        if len(self.names) == 1 and "pixel_values" in kwargs:
            kwargs[self.names[0]] = kwargs["pixel_values"]
        feeds = {k: v.numpy() for k, v in kwargs.items() if k in self.names and v is not None}
        if "pixel_mask" in self.names and self.session.get_inputs()[self.names.index("pixel_mask")].shape[1:] == [64, 64]:
            feeds["pixel_mask"] = np.ones((len(kwargs["pixel_values"]), 64, 64), np.int64)
        values = self.session.run(None, feeds)
        return ModelOutput({o.name: torch.from_numpy(v) for o, v in zip(self.session.get_outputs(), values)})


class Seq2SeqGraph(PreTrainedModel, GenerationMixin):
    """The two graphs of an encoder and a decoder, which computes all tokens again each time."""

    def __init__(self, path, dtype, main_input_name="input_ids"):
        super().__init__(AutoConfig.from_pretrained(path))
        self.main_input_name = main_input_name
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.encoder = Graph(path, dtype, "encoder_model")
        self.encoder.main_input_name = main_input_name
        self.decoder = Graph(path, dtype, "decoder_model_merged")
        self.generation_config = GenerationConfig.from_pretrained(path)
        self.past = {i.name: torch.zeros([d if isinstance(d, int) else 1 if "batch" in d else 0 for d in i.shape]) for i in self.decoder.session.get_inputs() if "past" in i.name}

    def get_encoder(self, *_, **__):
        return self.encoder

    def prepare_inputs_for_generation(self, decoder_input_ids, input_ids=None, pixel_values=None, encoder_outputs=None, attention_mask=None, **_):
        return {"decoder_input_ids": decoder_input_ids, "encoder_outputs": encoder_outputs, "attention_mask": attention_mask}

    def forward(self, input_ids=None, pixel_values=None, decoder_input_ids=None, encoder_outputs=None, attention_mask=None, **_):
        rows = decoder_input_ids.shape[0]
        out = self.decoder(input_ids=decoder_input_ids, encoder_hidden_states=encoder_outputs["last_hidden_state"], encoder_attention_mask=attention_mask,
                           use_cache_branch=torch.tensor([False]), **{k: v.expand(rows, *v.shape[1:]) for k, v in self.past.items()})
        return Seq2SeqLMOutput(logits=out["logits"])


def same(a, b, path=""):
    """The largest difference of two numbers; raises for anything else that differs."""
    if isinstance(a, np.ndarray):  # an image or a tensor: the average difference, as a part of the range
        got = np.fromfile(b["file"], np.uint8) if "file" in b else np.array(b["values"], np.float32)
        if "file" in b:
            os.unlink(b["file"])
        assert a.size == got.size, f"{path}: {a.shape} and {b['shape']}"
        got = got.reshape(a.shape).astype(np.float64)
        return float(np.abs(a - got).mean() / max(255 if a.dtype == np.uint8 else np.ptp(a), 1e-9))
    if isinstance(a, dict):
        return max((same(a[k], b[k], f"{path}.{k}") for k in a), default=0)
    if isinstance(a, list):
        assert len(a) == len(b), f"{path}: {len(a)} and {len(b)} items\n  {a}\n  {b}"
        return max((same(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))), default=0)
    if ".box[" in path:  # transformers cuts off the part of a pixel; tolerate one that is nearly there
        assert abs(int(b) - a) <= (abs(b - round(b)) < 1e-2), f"{path}: {a!r} and {b!r}"
        return 0
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b)
    if path.endswith(".word"):  # transformers does not remove the spaces that its tokenizer adds
        a, b = a.replace(" ", ""), b.replace(" ", "")
    assert a == b, f"{path}: {a!r} and {b!r}"
    return 0


def check(name, dtype, task, cases, expected, tolerance=1e-4):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cases, f)
    done = subprocess.run([RUN, task, f"{MODELS}/{name}", dtype, f.name], capture_output=True, text=True)
    os.unlink(f.name)
    failed = 0
    if done.returncode:
        failed, worst = 1, done.stderr.strip()
    else:
        worst = []
        for got, want in zip(json.loads(done.stdout), expected):
            try:
                worst.append(f"{same(want, got):.1g}")
                failed += float(worst[-1]) > tolerance
            except (AssertionError, KeyError) as e:
                failed += 1
                worst.append(f"{type(e).__name__} {e}")
    print("FAILED" if failed else "ok    ", f"{task:28} {name:48}", *(worst if isinstance(worst, list) else [worst]))
    return failed


# transformers pads the last part of a long text, which changes the numbers of a quantized graph
TOLERANCE = {"token_classification": 1e-3}
# How weights lie in memory changes how ONNX Runtime rounds in the first layers of this one, and quantization makes it grow
TOLERANCES_OF_MODELS = {"Xenova/dpt-hybrid-midas": 2e-2}
CHECKS = []


def model(name, dtype="q8"):
    def add(f):
        CHECKS.append((name, dtype, f))
        return f
    return add


def tokenizer_of(path):
    with open(f"{path}/tokenizer.json") as f:
        file = json.load(f)
    if (file["normalizer"] or {}).get("precompiled_charsmap", "") is None:  # transformers.js takes this; `tokenizers` does not
        file["normalizer"] = None
        return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(file)), eos_token="</s>", unk_token="<unk>", pad_token="<pad>")
    try:
        return AutoTokenizer.from_pretrained(path)
    except (ValueError, TypeError):  # the class is of a newer version, or needs other files
        return PreTrainedTokenizerFast.from_pretrained(path)


def text_pipeline(task, path, dtype, **options):
    return pipeline(task, model=Graph(path, dtype), tokenizer=tokenizer_of(path), **options)


def in_bytes(text, item):
    """Our offsets are bytes."""
    return {**item, "start": len(text[: item["start"]].encode()), "end": len(text[: item["end"]].encode())}


LONG = " ".join(f"In {1900 + i}, Ada Lovelace went from Zürich to New York City to work for the United Nations." for i in range(60))


@model("Xenova/bert-base-multilingual-cased-ner-hrl")
def token_classification(path, dtype):
    p = text_pipeline("token-classification", path, dtype, stride=64)
    cases = [{"input": t, "options": {"aggregation_strategy": s, "stride": 64}}
             for t in ["My name is Sarah Johnson and I live in Côte d'Ivoire, near São Paulo-Süd.", "Angela Merkel besuchte 2015 die Universität Zürich.", "nothing here", LONG]
             for s in ["none", "simple", "first", "average", "max"]]
    expected = []
    for c in cases:
        found = p(c["input"], aggregation_strategy=c["options"]["aggregation_strategy"])
        expected.append([{"label": e.get("entity", e.get("entity_group")), "score": float(e["score"]), **{k: in_bytes(c["input"], e)[k] for k in ("word", "start", "end")}} for e in found])
    return "token-classification", cases, expected


@model("Xenova/distilbert-base-cased-distilled-squad")
def question_answering(path, dtype):
    p = text_pipeline("question-answering", path, dtype)
    context = "Zoë was born in Côte d'Ivoire in 1987. She moved to Zürich with her brother, and studied physics there until 2011."
    questions = [("Where was Zoë born?", context), ("What did she study?", context), ("Who went to New York City in 1950?", LONG)]
    cases = [{"input": {"question": q, "context": c}, "options": o} for q, c in questions
             for o in [{}, {"top_k": 4}, {"top_k": 3, "handle_impossible_answer": True}, {"top_k": 3, "align_to_words": False, "max_answer_len": 4}]]
    expected = []
    for c in cases:
        found = p(**c["input"], **c["options"])
        found = found if isinstance(found, list) else [found]
        expected.append([in_bytes(c["input"]["context"], a) for a in found])
    return "question-answering", cases, expected


@model("onnx-community/ettin-encoder-32m-ONNX", "fp32")
@model("Xenova/bert-base-uncased")
def fill_mask(path, dtype):
    p = text_pipeline("fill-mask", path, dtype)
    cases = [{"input": t, "options": o} for t, o in [
        ("The capital of France is [MASK].", {}),
        ("[MASK] is the largest [MASK] in the world.", {"top_k": 2}),
        ("The capital of France is [MASK].", {"targets": ["rome", "paris"]})]]
    expected = []
    for c in cases:
        found = p(c["input"], **c["options"])
        expected.append(found if isinstance(found[0], list) else [found])
    return "fill-mask", cases, expected


@model("Xenova/distilbert-base-uncased-mnli")
def zero_shot_classification(path, dtype):
    p = text_pipeline("zero-shot-classification", path, dtype)
    labels = ["mobile", "billing", "website", "account access"]
    text = "Last week I upgraded my iOS version and ever since then my phone has been overheating."
    cases = [{"input": text, "options": {"candidate_labels": labels, **o}} for o in [{}, {"multi_label": True}, {"hypothesis_template": "It is about {}."}, {"candidate_labels": ["mobile"]}]]
    expected = []
    for c in cases:
        # One by one: the numbers of a quantized graph depend on what else is in the batch
        found = p(c["input"], **c["options"])
        expected.append([{"label": l, "score": s} for l, s in zip(found["labels"], found["scores"])])
    return "zero-shot-classification", cases, expected


def text2text(path, dtype, task, cases, prefix=lambda options: ""):
    """The tokens are those of generate(), without the pipeline around it."""
    net, tokenizer = Seq2SeqGraph(path, dtype), tokenizer_of(path)
    expected = []
    for c in cases:
        options = dict(c["options"])
        languages = [options.pop(k, "") for k in ("src_lang", "tgt_lang")]
        key = f"translation_{languages[0]}_to_{languages[1]}" if languages[0] else task
        own = dict((net.config.task_specific_params or {}).get(key, {}))
        tokens = tokenizer(own.pop("prefix", net.config.prefix or "") + c["input"], return_tensors="pt", truncation=True)
        tokens.pop("token_type_ids", None)
        with torch.no_grad():
            ids = net.generate(**tokens, **{**own, **options}, do_sample=False)
        expected.append({"text": tokenizer.decode(ids[0], skip_special_tokens=True)})
    return task, cases, expected


TOWER = ("The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. "
         "Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the "
         "Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler "
         "Building in New York City was finished in 1930.")
BEAMS = [{"num_beams": 1}, {}, {"num_beams": 3, "length_penalty": -1.0, "early_stopping": False}, {"num_beams": 2, "early_stopping": "never", "max_new_tokens": 12}]


@model("Xenova/distilbart-cnn-6-6", "fp32")
def summarization(path, dtype):
    return text2text(path, dtype, "summarization", [{"input": TOWER, "options": o} for o in BEAMS])


@model("Xenova/t5-small", "fp32")
def translation_t5(path, dtype):
    return text2text(path, dtype, "translation", [{"input": t, "options": {"src_lang": "en", "tgt_lang": to, **o}}
                                                  for t in ["Hello, how are you?", TOWER] for to in ["de", "fr"] for o in BEAMS])


@model("Xenova/opus-mt-en-zh", "fp32")
def translation_marian(path, dtype):
    return text2text(path, dtype, "translation", [{"input": t, "options": o} for t in ["Hello, how are you?", "It is raining, so take an umbrella with you."] for o in BEAMS])


def pictures():
    """The names of files that run_pipeline can read, and the pictures."""
    out = []
    for f in sorted(glob.glob(os.environ.get("TFCPP_TEST_IMAGES", "") + "/*.[jp][pn]g")):
        name = os.path.join(tempfile.gettempdir(), os.path.basename(f) + ".ppm")
        Image.open(f).convert("RGB").save(name)
        out.append((name, Image.open(name)))
    assert out, "TFCPP_TEST_IMAGES has no pictures"
    return out


def image_pipeline(task, path, dtype, **options):
    return pipeline(task, model=Graph(path, dtype), image_processor=AutoImageProcessor.from_pretrained(path, use_fast=False), **options)


def image_task(task, path, dtype, options, convert, **parts):
    p = image_pipeline(task, path, dtype, **parts)
    images = pictures()
    cases = [{"input": name, "options": o} for name, _ in images for o in options]
    return task, cases, [convert(p(image, **o)) for _, image in images for o in options]


@model("Xenova/mobilevit-small", "fp32")
@model("Xenova/convnext-tiny-224", "fp32")
@model("Xenova/vit-base-patch16-224")
def image_classification(path, dtype):
    return image_task("image-classification", path, dtype, [{}], lambda r: r)


@model("Xenova/siglip-base-patch16-224")
@model("Xenova/clip-vit-base-patch32")
def zero_shot_image_classification(path, dtype):
    labels = ["two cats", "a tiger", "an invoice", "a street at night"]
    return image_task("zero-shot-image-classification", path, dtype, [{"candidate_labels": labels}], lambda r: r, tokenizer=tokenizer_of(path))


@model("Xenova/vit-base-patch16-224")
def image_feature_extraction(path, dtype):
    return image_task("image-feature-extraction", path, dtype, [{}], np.array)


def detections(found):
    """Our boxes are not rounded, so the comparison does that."""
    return [{"label": d["label"], "score": d["score"], "box": list(d["box"].values())} for d in sorted(found, key=lambda d: -d["score"])]


@model("onnx-community/dfine_s_coco-ONNX", "fp32")
@model("onnx-community/rtdetr_r18vd", "fp32")
@model("Xenova/yolos-tiny", "fp32")
@model("Xenova/detr-resnet-50")
def object_detection(path, dtype):
    return image_task("object-detection", path, dtype, [{}, {"threshold": 0.9}], detections)


@model("Xenova/owlv2-base-patch16-ensemble")
@model("Xenova/owlvit-base-patch32", "fp32")
def zero_shot_object_detection(path, dtype):
    labels = ["a cat", "a remote control", "a car"]
    return image_task("zero-shot-object-detection", path, dtype, [{"candidate_labels": labels}], detections, tokenizer=tokenizer_of(path))


def segments(found):
    return [{**s, "mask": np.array(s["mask"])} for s in found]


@model("onnx-community/maskformer-swin-tiny-ade", "fp32")
@model("Xenova/segformer-b0-finetuned-ade-512-512", "fp32")
@model("Xenova/detr-resnet-50-panoptic")
def image_segmentation(path, dtype):
    return image_task("image-segmentation", path, dtype, [{}] if "segformer" in path else [{}, {"subtask": "semantic"}], segments)


@model("Xenova/dpt-hybrid-midas")
@model("Xenova/glpn-nyu")
@model("onnx-community/depth-anything-v2-small", "fp32")
def depth_estimation(path, dtype):
    return image_task("depth-estimation", path, dtype, [{}], lambda r: {"predicted_depth": r["predicted_depth"].numpy(), "depth": np.array(r["depth"])})


def sounds(rate, *seconds):
    """Parts of the first recording with that rate, each as a file and as samples."""
    for path in sorted(glob.glob(f"{os.environ['TFCPP_TEST_AUDIO']}/*.wav")):
        with wave.open(path) as f:
            if f.getframerate() != rate:
                continue
            samples = np.frombuffer(f.readframes(f.getnframes()), np.int16).reshape(-1, f.getnchannels())[:, 0]
        directory = tempfile.mkdtemp()
        atexit.register(shutil.rmtree, directory)
        out = []
        for n in seconds:
            out.append((f"{directory}/{n}.wav", samples[:int(n * rate)].astype(np.float32) / 32768))
            with wave.open(out[-1][0], "wb") as f:
                f.setparams((1, 2, rate, 0, "NONE", None))
                f.writeframes(samples[:int(n * rate)].tobytes())
        return out
    raise SystemExit(f"no recording with {rate} Hz in TFCPP_TEST_AUDIO")


@model("Xenova/wav2vec2-base-superb-ks")
@model("Xenova/ast-finetuned-audioset-10-10-0.4593", "fp32")
def audio_classification(path, dtype):
    p = pipeline("audio-classification", model=Graph(path, dtype), feature_extractor=AutoFeatureExtractor.from_pretrained(path))
    files = sounds(16000, 1, 11)
    return "audio-classification", [{"input": name} for name, _ in files], [p(x, top_k=5) for _, x in files]


@model("Xenova/clap-htsat-unfused", "fp32")
@model("Xenova/larger_clap_general")
def zero_shot_audio_classification(path, dtype):
    p = pipeline("zero-shot-audio-classification", model=Graph(path, dtype), feature_extractor=AutoFeatureExtractor.from_pretrained(path), tokenizer=tokenizer_of(path))
    np.random.randint = lambda low, high: (high - 1) // 2  # transformers takes a random part of long audio
    options = {"candidate_labels": ["a person who speaks", "music", "a dog that barks"]}
    files = sounds(48000, 3, 7.3, 10, 25.7)
    return "zero-shot-audio-classification", [{"input": name, "options": options} for name, _ in files], [p(x, **options) for _, x in files]


@model("Xenova/vit-gpt2-image-captioning", "fp32")
def image_to_text(path, dtype):
    net, tokenizer, processor = Seq2SeqGraph(path, dtype, "pixel_values"), tokenizer_of(path), AutoImageProcessor.from_pretrained(path, use_fast=False)
    options = [{"num_beams": 1, "max_new_tokens": 20}, {"num_beams": 3, "max_new_tokens": 20}]
    images = pictures()
    expected = []
    for _, image in images:
        for o in options:
            with torch.no_grad():
                ids = net.generate(pixel_values=processor(image, return_tensors="pt")["pixel_values"], **o, do_sample=False)
            expected.append({"text": tokenizer.decode(ids[0], skip_special_tokens=True).strip()})
    return "image-to-text", [{"input": name, "options": o} for name, _ in images for o in options], expected


@model("Xenova/donut-base-finetuned-docvqa")
def document_question_answering(path, dtype):
    net, tokenizer, processor = Seq2SeqGraph(path, dtype, "pixel_values"), tokenizer_of(path), AutoImageProcessor.from_pretrained(path, use_fast=False)
    name, image = pictures()[0]
    question = "What animals are there?"
    prompt = tokenizer(f"<s_docvqa><s_question>{question}</s_question><s_answer>", add_special_tokens=False, return_tensors="pt").input_ids
    with torch.no_grad():
        ids = net.generate(pixel_values=processor(image, return_tensors="pt")["pixel_values"], decoder_input_ids=prompt, do_sample=False, max_new_tokens=12)
    text = tokenizer.decode(ids[0][prompt.shape[1]:]).split("</s_answer>")[0].replace("</s>", "").strip()
    return "document-question-answering", [{"input": {"image": name, "question": question}, "options": {"max_new_tokens": 12}}], [{"answer": text}]


@model("Xenova/swin2SR-classical-sr-x2-64", "fp32")
def image_to_image(path, dtype):
    p = image_pipeline("image-to-image", path, dtype)
    images = [(name, image) for name, image in pictures() if image.width * image.height < 100000]
    # Without the border that the processor adds
    return "image-to-image", [{"input": name} for name, _ in images], [np.array(p(image))[: 2 * image.height, : 2 * image.width] for _, image in images]


if __name__ == "__main__":
    failed = 0
    for name, dtype, f in CHECKS:
        if WANTED and not any(w in name or w in f.__name__ for w in WANTED):
            continue
        failed += check(name, dtype, *f(f"{MODELS}/{name}", dtype), TOLERANCES_OF_MODELS.get(name, TOLERANCE.get(f.__name__, 1e-4)))
    sys.exit(failed > 0)
