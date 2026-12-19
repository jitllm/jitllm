#!/usr/bin/env python3
"""Record transformers' answer for a vision tower read from SAFETENSORS.

    $JITLLM_HF_PY scripts/hfvisiongold.py [name ...]
    JITLLM_MODELS=/path/to/models   (where the checkpoint directories are)

-> testdata/golden/hfvision/<name>.json

Every other vision golden is recorded beside a GGUF pair, because that is how
those fixtures were built. This one is recorded beside the publisher's own
directory -- config.json and model.safetensors, nothing else -- which is the
path a real checkpoint takes: the class statement's pictures block, its
tensors read out of the safetensors file, and the processor's steps from the
published config. The checkpoint is hfgold.py's (it builds and refreshes it);
this script only reads it.

THE ORACLE IS the checkpoint's OWN transformers class, through
get_image_features, over a picture the processor does not resize, so the
preprocessing is comparable sample by sample.

The golden carries, for one picture:

    rgb, h, w   the picture's bytes
    grid        pixel_values' (t, h, w) patch grid
    px          those pixel values back as [y][x][channel], the engine's
                picture op's own output
    patch       the patch embedding alone, before the position table
    stem        the rows the ENTRY leaves: the patch embedding plus the
                position table resampled to the grid, what block 0 reads
    vit         the rows the blocks hand the head (the merger's input)
    vitn        those rows through the head's own norm, which is what a head
                cut back to that one op writes
    embd        the tower's merged rows
    embd_a8     the same with the engine's Q8_0 matrices and int8
                activations, which is the bound the engine is held to
"""
import json
import os
import sys

import numpy as np
import torch

import qwenvlgold as qvl
import refenv

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = refenv.models()
OUT = os.path.join(HERE, "..", "testdata", "golden", "hfvision")

# Each checkpoint, its transformers class, the bounds the class statement's
# smart_resize carries (convert/projectors.json, since the fixture carries no
# preprocessor_config.json of its own), and a picture size that resize leaves
# alone: at least min_pixels, a multiple of patch*merge on both sides, and NOT
# square, so a row read at the wrong side of the grid moves the rows.
SPECS = {
    "synth-hf-qwen35": ("Qwen3_5ForConditionalGeneration", (224, 352), (65536, 16777216)),
}


def processor(cfg, bounds):
    # transformers' default image backend is torchvision's, which the
    # reference venv does not carry; the PIL one reads the same config.
    from transformers import Qwen2VLImageProcessorPil
    v = cfg.vision_config
    return Qwen2VLImageProcessorPil(
        patch_size=v.patch_size, merge_size=v.spatial_merge_size,
        temporal_patch_size=v.temporal_patch_size,
        min_pixels=bounds[0], max_pixels=bounds[1],
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711])


def with_tower_rows(m, run):
    """run(), and the rows the tower hands its head -- the merger's input,
    before the post-norm and the merge. A whole-tower comparison cannot say
    WHERE it diverges; this splits the blocks from the head."""
    seen = {}
    hs = [m.model.visual.patch_embed.register_forward_hook(
              lambda mod, inp, out: seen.__setitem__("patch", out.detach().clone())),
          m.model.visual.blocks[0].register_forward_pre_hook(
              lambda mod, inp: seen.__setitem__("stem", inp[0].detach().clone())),
          m.model.visual.merger.register_forward_pre_hook(
              lambda mod, inp: seen.__setitem__("rows", inp[0].detach().clone())),
          m.model.visual.merger.norm.register_forward_hook(
              lambda mod, inp, out: seen.__setitem__("normed", out.detach().clone()))]
    try:
        out = run()
    finally:
        for h in hs:
            h.remove()
    for k in ("patch", "stem", "rows", "normed"):
        if k not in seen:
            sys.exit(f"hfvisiongold: the merger's {k} never ran, so there are no tower rows to record")
    return out, seen["patch"], seen["stem"], seen["rows"], seen["normed"]


def record(name):
    import transformers
    clsname, (h, w), bounds = SPECS[name]
    d = os.path.realpath(os.path.join(MODELS, name))
    if not os.path.exists(os.path.join(d, "config.json")):
        sys.exit(f"hfvisiongold: no checkpoint at {d}: run hfgold.py {name} first")
    cls = getattr(transformers, clsname)
    cfg = transformers.AutoConfig.from_pretrained(d)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    m = cls.from_pretrained(d, config=cfg, dtype=torch.float32).eval()

    # Stripes a few pixels wide, not a smooth gradient: a merge of 2 reorders
    # ADJACENT patches, and on a gradient those are nearly equal, so the
    # raster-order violation barely moves the rows.
    img = qvl.texture(h, w)
    pv = processor(cfg, bounds)(images=[img], return_tensors="pt")
    thw = pv["image_grid_thw"]
    gt, gh, gw = [int(x) for x in thw[0]]
    merge, patch = cfg.vision_config.spatial_merge_size, cfg.vision_config.patch_size
    if gh * patch != h or gw * patch != w:
        sys.exit(f"hfvisiongold: the processor resized {h}x{w} to {gh*patch}x{gw*patch}: pick a size it leaves "
                 f"(at least {bounds[0]} pixels, each side a multiple of {patch*merge})")
    px = qvl.unpatch(pv["pixel_values"], gh, gw, merge, patch)
    feats, patch, stem, vit, vitn = with_tower_rows(m, lambda: qvl.image_features(m, pv["pixel_values"], thw))

    mq = cls.from_pretrained(d, config=cfg, dtype=torch.float32).eval()
    qvl.quantize_tower(mq)
    (feats_a8, _), patch_a8, stem_a8, vit_a8, vitn_a8 = with_tower_rows(
        mq, lambda: qvl.image_features_a8(mq, pv["pixel_values"], thw))

    g = {"class": clsname,
         "image": {"h": h, "w": w, "rgb": qvl.b64(img), "grid": [gh, gw],
                   "px": qvl.flat(px), "patch": qvl.flat(patch), "patch_a8": qvl.flat(patch_a8),
                   "stem": qvl.flat(stem), "stem_a8": qvl.flat(stem_a8),
                   "vit": qvl.flat(vit), "vit_a8": qvl.flat(vit_a8),
                   "vitn": qvl.flat(vitn), "vitn_a8": qvl.flat(vitn_a8),
                   "embd": qvl.flat(feats), "embd_a8": qvl.flat(feats_a8)}}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name + ".json")
    with open(p, "w") as f:
        json.dump(g, f)
    print(f"{name}: {gh}x{gw} patches, patch {tuple(patch.shape)}, stem {tuple(stem.shape)}, {vit.shape[0]} tower rows of {vit.shape[-1]}, "
          f"{feats.shape[0]} merged rows of {feats.shape[1]} -> {p}")


def main():
    names = sys.argv[1:] or list(SPECS)
    for n in names:
        if n not in SPECS:
            sys.exit(f"hfvisiongold: {n} is not one of {', '.join(SPECS)}")
        record(n)


if __name__ == "__main__":
    main()
