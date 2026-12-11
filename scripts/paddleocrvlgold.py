#!/usr/bin/env python3
"""Build the PaddleOCR-VL fixture and record the publisher's answers.

    $PADDLE_PY scripts/paddleocrvlgold.py

    PADDLE_PY  a venv with torch and transformers 4.55.4, the release the
               checkpoint's own code was written against (config.json's
               transformers_version); transformers 5 has dropped names it imports
    JITLLM_MODELS, LCPP_SRC   as scripts/refenv.py reads them
    POVL_SRC  a PaddleOCR-VL checkpoint directory: its code, tokenizer and
              processor (no weights are read); default
              $JITLLM_MODELS/paddleocrvl/hf/PaddleOCR-VL-1.8
    POVL_HF   where the fixture's own checkpoint is written; default
              $JITLLM_MODELS/paddleocrvl/fixtures

-> $JITLLM_MODELS/synth-paddleocrvl.gguf, mmproj-synth-paddleocrvl.gguf and
   testdata/golden/qwenvl/synth-paddleocrvl.json

THE ORACLE IS THE PUBLISHER'S OWN modeling_paddleocr_vl.py, loaded with
trust_remote_code from the checkpoint: transformers' own port of the class
resamples the position table with align_corners=True, where the publisher's
code (and the GGUF's runtime) resample it with align_corners=False, which is
what the weights were trained under. Both GGUFs are written by llama.cpp's
convert_hf_to_gguf.py. The fixture is PaddleOCRVLForConditionalGeneration at
toy size with every parameter randomised: a SigLIP tower (LayerNorm, GELU-tanh
MLP, biased q/k/v), a learned 8x8 table resampled BILINEAR (half-pixel) to the
picture's grid and added per patch in raster order, the 2-D rotary over NEOX
halves (the first quarter of the pairs by the row, the second by the column),
then the projector: a LayerNorm on each patch, the 2x2 shuffle, linear, GELU,
linear; in front of ERNIE 4.5's text model under M-RoPE (sections [4, 6, 6]).

The golden carries the picture, its merged grid, the tower's rows at f32, at
the converter's Q8_0 and at the engine's int8 activations, every row's
(t, h, w) position and the rope delta, the logits at the prompt's last row and
every continuation row, and a strip of engine/testdata/ocr-invoice.png the
processor resizes, its height under the factor: the publisher's smart_resize
carries the strip up to one factor before it rounds (prep).
"""
import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwenvlgold as q  # noqa: E402  (its picture, quantizers and perturbation)
import refenv  # noqa: E402  (where things are: environment variables only)

OUT = os.path.join(HERE, "..", "testdata", "golden", "qwenvl")
NAME = "synth-paddleocrvl"
NLOGIT = 512
IMG_H, IMG_W = 84, 140
# The strip: 20 rows, carried to 28 and its width with it, inside bounds that
# keep it at that size.
PREP_BOX = (20, 60, 220, 80)
PREP_MIN, PREP_MAX = 28 * 28, 28 * 28 * 20
FIX_MIN, FIX_MAX = 28 * 28 * 4, 28 * 28 * 64


def build(models, src, hfdir, lcpp):
    from transformers import AutoConfig, AutoModelForCausalLM
    d = os.path.join(hfdir, NAME)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in os.listdir(src):
        if f.endswith(".py") or f in ("tokenizer.model", "tokenizer.json", "tokenizer_config.json",
                                      "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
                                      "generation_config.json", "processor_config.json"):
            shutil.copy(os.path.join(src, f), d)
    c = json.load(open(os.path.join(src, "config.json")))
    c.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, max_position_embeddings=4096,
             rope_scaling={"mrope_section": [4, 6, 6], "rope_type": "default", "type": "default"})
    c["vision_config"].update(hidden_size=64, intermediate_size=100, num_attention_heads=4,
                              num_hidden_layers=3, image_size=112)
    json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=2)
    pc = json.load(open(os.path.join(src, "preprocessor_config.json")))
    pc.update(min_pixels=FIX_MIN, max_pixels=FIX_MAX)
    json.dump(pc, open(os.path.join(d, "preprocessor_config.json"), "w"), indent=2)
    cfg = AutoConfig.from_pretrained(d, trust_remote_code=True)
    cfg._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    torch.manual_seed(20261210)
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32).float().eval()
    q.perturb(m)
    with torch.no_grad():
        for n, p in m.named_parameters():
            mod = n.split(".")[-2] if "." in n else ""
            if n.endswith("position_embedding.weight"):
                p.copy_(torch.randn_like(p) * 4)
            elif n.endswith("patch_embedding.weight"):
                # Half, beside the table at x4: the table's resampling is
                # load-bearing (aligned corners move the rows 6.4e-2) and the
                # picture is too (a grey one moves them 2.9e-1); at 0.1 the
                # table drowned the picture (2.1e-2).
                p.mul_(0.5)
            elif ((n.startswith("model.") or n.startswith("lm_head")) and n.endswith("weight")
                  and "norm" not in mod):
                # The text model at half perturb's scale, as the Kimi-VL and
                # GLM fixtures take it: a toy model at 0.2 amplifies the
                # tower's int8 past its own argmax margins.
                p.mul_(0.5)
    m.save_pretrained(d, safe_serialization=True)
    for kind, dst in (("", NAME + ".gguf"), ("--mmproj", "mmproj-" + NAME + ".gguf")):
        args = [sys.executable, os.path.join(lcpp, "convert_hf_to_gguf.py"), d, "--outtype", "f32",
                "--outfile", os.path.join(models, dst)]
        if kind:
            args.append(kind)
        subprocess.run(args, check=True)
    return m, d


def processor(d, **kw):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(d, trust_remote_code=True, **kw)


def unpatch(pv, gh, gw, patch):
    # pixel_values back to [y][x][channel]: raster patches of (c, py, px).
    return pv.reshape(gh, gw, 3, patch, patch).permute(0, 3, 1, 4, 2).reshape(gh * patch, gw * patch, 3)


def run(m, ids, pv, thw):
    # The model's forward over the whole sequence, and the projector's rows
    # it placed in the picture's slots.
    got = []
    h = m.mlp_AR.register_forward_hook(lambda mod, inp, out: got.append(torch.cat(list(out), 0)))
    try:
        with torch.no_grad():
            out = m(input_ids=torch.tensor([ids]), pixel_values=pv, image_grid_thw=thw, use_cache=False)
    finally:
        h.remove()
    return out.logits[0], got[0]


def quantize(m):
    # The tower's and projector's matrices at the converter's Q8_0, the patch
    # embedding flattened over (channel, py, px) as the converter stores it.
    with torch.no_grad():
        for n, p in m.named_parameters():
            if not (n.startswith("visual.") or n.startswith("mlp_AR.")):
                continue
            if not n.endswith("weight") or "position_embedding" in n or p.ndim < 2:
                continue
            if p.ndim == 4:
                p.copy_(q.q8rows(p.reshape(p.shape[0], -1)).reshape(p.shape))
            else:
                p.copy_(q.q8rows(p))


def run_a8(m, ids, pv, thw):
    hs = [mod.register_forward_pre_hook(lambda mod, inp: (q.qact(inp[0]),))
          for n, mod in m.named_modules()
          if (n.startswith("visual.") or n.startswith("mlp_AR.")) and isinstance(mod, torch.nn.Linear)]
    try:
        return run(m, ids, pv, thw)
    finally:
        for h in hs:
            h.remove()


def main():
    from PIL import Image
    models, lcpp = refenv.models(), refenv.lcpp_src()
    src = refenv.under("POVL_SRC", "paddleocrvl", "hf", "PaddleOCR-VL-1.8")
    hfdir = refenv.under("POVL_HF", "paddleocrvl", "fixtures")
    m, d = build(models, src, hfdir, lcpp)
    cfg = m.config
    img = q.picture(IMG_H, IMG_W)
    enc = processor(d)(images=[Image.fromarray(img)], do_resize=False, return_tensors="pt")
    pv, thw = enc["pixel_values"], enc["image_grid_thw"]
    _, gh, gw = [int(v) for v in thw[0]]
    nimg = gh * gw // 4
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(d)
    text = tok.apply_chat_template([{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "OCR:"}]}], add_generation_prompt=True, tokenize=False)
    before, after = text.split("<|IMAGE_PLACEHOLDER|>")
    pre = tok.encode(before, add_special_tokens=False)
    post = tok.encode(after, add_special_tokens=False)
    cont = tok.encode("A disc on a gradient.", add_special_tokens=False)
    ids = pre + [cfg.image_token_id] * nimg + post + cont
    lg, feats = run(m, ids, pv, thw)
    if feats.shape[0] != nimg:
        sys.exit(f"the projector emits {feats.shape[0]} rows and the prompt holds {nimg}")
    mq = copy.deepcopy(m)
    quantize(mq)
    _, feats_q8 = run(mq, ids, pv, thw)
    _, feats_a8 = run_a8(mq, ids, pv, thw)
    with torch.no_grad():
        pos, delta = m.get_rope_index(torch.tensor([ids]), image_grid_thw=thw)
    first = len(pre) + nimg + len(post) - 1
    rows = [{"argmax": int(r.argmax()), "max": float(r.max()),
             "head": [round(float(x), 7) for x in r[:NLOGIT]]} for r in lg[first:]]
    g = {"pre": pre, "post": post, "cont": cont,
         "image": {"h": IMG_H, "w": IMG_W, "rgb": q.b64(img), "grid": [1, gh // 2, gw // 2],
                   "embd": [round(float(x), 8) for x in feats.reshape(-1)],
                   "embd_q8": [round(float(x), 8) for x in feats_q8.reshape(-1)],
                   "embd_a8": [round(float(x), 8) for x in feats_a8.reshape(-1)]},
         "pos": pos[:, 0, :].T.tolist(),
         "delta": int(delta.reshape(-1)[0]),
         "logits": rows}
    strip = np.asarray(Image.open(os.path.join(HERE, "..", "engine", "testdata", "ocr-invoice.png"))
                       .convert("RGB").crop(PREP_BOX))
    ph_, pw_ = strip.shape[:2]
    penc = processor(d, min_pixels=PREP_MIN, max_pixels=PREP_MAX)(images=[Image.fromarray(strip)],
                                                                  return_tensors="pt")
    _, ph, pw = [int(v) for v in penc["image_grid_thw"][0]]
    g["prep"] = {"h": ph_, "w": pw_, "min": PREP_MIN, "max": PREP_MAX, "rgb": q.b64(strip),
                 "out_h": ph * 14, "out_w": pw * 14,
                 "px": [round(float(x), 5) for x in unpatch(penc["pixel_values"], ph, pw, 14).reshape(-1)]}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, NAME + ".json"), "w") as f:
        json.dump(g, f)
    a, b = feats_a8.reshape(-1).double(), feats.reshape(-1).double()
    print(f"{NAME}: {len(ids)} rows, grid {gh}x{gw} patches, {nimg} image rows, strip {pw_}x{ph_} -> "
          f"{pw * 14}x{ph * 14}; int8 moves the tower {float(((a - b) ** 2).sum() / (b ** 2).sum()):.3e}")


if __name__ == "__main__":
    main()
