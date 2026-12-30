"""Makes the ONNX files of Pocket TTS, in the layout of Optimum and with the graphs that onnx-community has for Phonon, its sibling.

    pip install torch "transformers>=5.28" onnx onnxscript
    python tools/export_pocket_tts.py eustlb/pocket-tts pocket-tts-ONNX

The first is a repo or directory in the format of transformers. `mimi_encoder` makes voices of recordings; the others speak.
"""
import json
import os
import shutil
import sys

import numpy as np
import onnx_ir
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, DynamicCache, PocketTTSForConditionalGeneration
from transformers.exporters.exporter_onnx import _ONNX_TRANSLATION_TABLE, apply_onnx_ir_fixes
from transformers.exporters.utils import apply_fx_node_fixes, apply_patches

if len(sys.argv) != 3:
    sys.exit(__doc__)
src, out = sys.argv[1:]
if not os.path.isdir(src):
    src = snapshot_download(src)
torch.set_grad_enabled(False)
D = torch.export.Dim.DYNAMIC

def compute_marks(model, token):
    """One mark when there is a voice. The exporter cannot say so, as it takes every length as 2 or more; so it is an input until here."""
    graph = model.graph
    marks = next(x for x in graph.inputs if x.name == "marks")
    voice = next(x for x in graph.inputs if x.name == "audio_prompt_latents")
    nodes, make = [], lambda op, inputs, **a: (nodes.append(onnx_ir.node(op, inputs, a)), nodes[-1].outputs[0])[1]
    const = lambda x: make("Constant", [], value=onnx_ir.tensor(np.array(x, np.int64)))
    count = make("Min", [make("Shape", [voice], start=1, end=2), const([1])])
    value = make("Slice", [const([[token]]), const([0]), count, const([1])])
    value.name, value.dtype = "voice_mark", onnx_ir.DataType.INT64
    marks.replace_all_uses_with(value)
    graph.insert_before(graph[0], nodes)
    graph.inputs.remove(marks)

def save(module, args, names, outputs, shapes, name, change=None):
    with apply_patches("onnx"):
        program = torch.export.export(module, args, dynamic_shapes=shapes, strict=False)
        apply_fx_node_fixes("onnx", program.graph_module)
        onnx = torch.onnx.export(program, args=(), input_names=names, output_names=outputs, custom_translation_table=_ONNX_TRANSLATION_TABLE, opset_version=18, optimize=True)
    apply_onnx_ir_fixes(onnx)
    if change: change(onnx.model)
    os.makedirs(f"{out}/onnx", exist_ok=True)
    path = f"{out}/onnx/{name}.onnx"
    onnx_ir.save(onnx.model, path)
    print(path, flush=True)

lm = PocketTTSForConditionalGeneration.from_pretrained(src, dtype=torch.float32, attn_implementation="sdpa").eval()
c, layers = lm.config, lm.config.num_hidden_layers

class Frame(torch.nn.Module):
    """Makes one frame of: the voice, the text (both only in the first call) and the frames so far, of which it reads the last one."""
    def __init__(self):
        super().__init__()
        self.lm = lm
    def forward(self, marks, input_ids, audio_prompt_latents, attention_mask, position_ids, latents, noise, past):
        m = self.lm.model
        voice = torch.cat([m.embed_tokens(marks), m.audio_prompt_proj(audio_prompt_latents)], 1)
        last = torch.cat([m.bos_latent[None, None], (latents - self.lm.latent_mean) / self.lm.latent_std], 1)[:, -1:]
        x = torch.cat([voice, m.embed_tokens(input_ids), m.audio_latent_proj(last)], 1)
        cache = DynamicCache([(past[2 * i], past[2 * i + 1]) for i in range(layers)])
        y = m(inputs_embeds=x, attention_mask=attention_mask, position_ids=position_ids, cache=cache, use_cache=True).last_hidden_state[:, -1]
        made = self.lm.denormalize_latents(self.lm.sample_latent(y, noise[:, 0], lm.generation_config.num_flow_steps))
        made = torch.cat([latents, made[:, None]], 1)
        return (made, self.lm.eos_head(y), made.clone(), *[t for layer in cache.layers for t in (layer.keys, layer.values)])

text, voice, past, frames = 7, 5, 11, 3
new = 2 + voice + text + 1
kv = [torch.randn(1, c.num_key_value_heads, past, c.head_dim) for _ in range(2 * layers)]
args = (torch.full((1, 2), c.audio_prompt_bos_token_id), torch.randint(10, 100, (1, text)), torch.randn(1, voice, c.latent_dim), torch.ones(1, past + new, dtype=torch.long), torch.arange(past, past + new)[None], torch.randn(1, frames, c.latent_dim), torch.randn(1, 1, c.latent_dim), kv)
each = [f"{i}.{x}" for i in range(layers) for x in ("key", "value")]
save(Frame(), args,
     ["marks", "input_ids", "audio_prompt_latents", "attention_mask", "position_ids", "past_key_values.audio_latents", "noise"] + ["past_key_values." + x for x in each],
     ["audio_latents", "eos_logits", "present.audio_latents"] + ["present." + x for x in each],
     ({1: D}, {1: D}, {1: D}, {1: D}, {1: D}, {1: D}, None, [{2: D}] * len(kv)), "model", lambda model: compute_marks(model, c.audio_prompt_bos_token_id))

codec = AutoModel.from_pretrained(json.load(open(f"{src}/processor_config.json"))["audio_tokenizer"]["audio_tokenizer_name_or_path"], dtype=torch.float32, attn_implementation="sdpa").eval()
size = codec.config.frame_size

class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.codec = codec
    def forward(self, audio_latents, num_frames): # it is causal, so what follows does not change the frames that count
        audio = self.codec.decode(audio_latents, return_dict=True).audio_values
        keep = torch.arange(audio.shape[-1]) < num_frames * size
        return audio[:, :, keep], num_frames * size
save(Decoder(), (torch.randn(1, 13, codec.config.latent_dim), torch.tensor([12])), ["audio_latents", "num_frames"], ["audio_values", "audio_lengths"], ({1: D}, None), "mimi_decoder")

for layer in codec.modules(): # whole frames need no padding at the end of a convolution
    if type(layer).__name__ == "PocketTTSAudioTokenizerConv1d":
        layer._get_extra_padding_for_conv1d = lambda x: 0
        total = int(layer.padding_total)
        del layer.padding_total
        layer.padding_total = total
class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.codec = codec
    def forward(self, input_values):
        return self.codec.encode(input_values, return_dict=True).latents
save(Encoder(), (torch.randn(1, 1, size * 13),), ["input_values"], ["audio_prompt_latents"], ({2: D},), "mimi_encoder")

for name in os.listdir(src): # all but the weights
    if name.endswith((".json", ".jinja")):
        shutil.copy(f"{src}/{name}", out)
if os.path.isdir(f"{src}/voices"):
    shutil.copytree(f"{src}/voices", f"{out}/voices", dirs_exist_ok=True)
