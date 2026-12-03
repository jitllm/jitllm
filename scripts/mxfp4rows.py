#!/usr/bin/env python3
"""Cut a few rows of a released MXFP4 checkpoint's routed experts, and the
same rows of its BF16 release, into one small safetensors file.

    $JITLLM_HF_PY scripts/mxfp4rows.py [MX_REPO BF16_REPO LAYER EXPERT ROWS]

defaults: Amazon-FMR/Ergo Amazon-FMR/Ergo-bf16 1 3 8
-> $JITLLM_MODELS/real-ergo-mxfp4-rows/rows.safetensors

Both releases are read by HTTP ranges: the checkpoints are 626 GB and 2.2 TB,
past any box's disk, and the rows are what decides how the codes read. For
each of the layer's feed_forward.up_proj and down_proj it writes the MXFP4
release's tensors as published, cut to one expert and ROWS rows (codes uint8
[1, ROWS, in/2], <name>_scale uint8 [1, ROWS, in/32]), and beside them
<name>.reference, f32 [ROWS, in]: the BF16 release's rows, which it stores
[experts, in, out], transposed. The decoding is left to the converter's gate
(convert.TestMXFP4PairsReadAReleasedCheckpoint), so nothing here assumes the
nibble order or the scale's bias.
"""
import json
import os
import struct
import sys
import urllib.request

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refenv  # where things are: environment variables only (docs/testing.md)

MODELS = refenv.models()


def get(url, a=None, b=None):
    r = urllib.request.Request(url)
    if a is not None:
        r.add_header("Range", f"bytes={a}-{b}")
    with urllib.request.urlopen(r) as resp:
        return resp.read()


def shard(repo, name, index):
    u = f"https://huggingface.co/{repo}/resolve/main/{index[name]}"
    n = struct.unpack("<Q", get(u, 0, 7))[0]
    return u, json.loads(get(u, 8, 8 + n - 1)), 8 + n


def rows(u, header, base, name, r0, nr):
    t = header[name]
    s, e = t["data_offsets"]
    shape = t["shape"]
    rowb = (e - s) // (shape[0] * shape[1])
    off = base + s + r0 * rowb
    return get(u, off, off + nr * rowb - 1), shape, t["dtype"]


def main():
    a = sys.argv[1:]
    mx_repo = a[0] if len(a) > 0 else "Amazon-FMR/Ergo"
    bf_repo = a[1] if len(a) > 1 else "Amazon-FMR/Ergo-bf16"
    layer = int(a[2]) if len(a) > 2 else 1
    expert = int(a[3]) if len(a) > 3 else 3
    nr = int(a[4]) if len(a) > 4 else 8
    idx = "model.safetensors.index.json"
    mxi = json.loads(get(f"https://huggingface.co/{mx_repo}/resolve/main/{idx}"))["weight_map"]
    bfi = json.loads(get(f"https://huggingface.co/{bf_repo}/resolve/main/{idx}"))["weight_map"]
    out = {}
    for proj in ("up_proj", "down_proj"):
        n = f"layers.{layer}.feed_forward.{proj}"
        u, h, base = shard(mx_repo, n, mxi)
        codes, cs, cd = rows(u, h, base, n, expert * h[n]["shape"][1], nr)
        scl, ss, sd = rows(u, h, base, n + "_scale", expert * h[n + "_scale"]["shape"][1], nr)
        if cd != "U8" or sd != "U8" or len(cs) != 3 or ss[:2] != cs[:2] or ss[2] * 16 != cs[2]:
            sys.exit(f"{n}: codes {cd}{cs} and scales {sd}{ss} are not MXFP4 [E, out, in/2] and [E, out, in/32]")
        bn = n if n in bfi else n + ".weight"
        ub, hb, bb = shard(bf_repo, bn, bfi)
        bs = hb[bn]["shape"]
        cols = 2 * cs[2]
        if hb[bn]["dtype"] != "BF16" or bs != [cs[0], cols, cs[1]]:
            sys.exit(f"{bn}: {hb[bn]['dtype']}{bs} is not the BF16 [E, in, out] of {n}'s {cs}")
        raw, _, _ = rows(ub, hb, bb, bn, expert * bs[1], bs[1])
        ref = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(bs[1], bs[2])
        out[n] = torch.frombuffer(bytearray(codes), dtype=torch.uint8).reshape(1, nr, cs[2]).clone()
        out[n + "_scale"] = torch.frombuffer(bytearray(scl), dtype=torch.uint8).reshape(1, nr, ss[2]).clone()
        out[n + ".reference"] = ref[:, :nr].float().T.contiguous()
        print(f"{n}: {nr} rows of expert {expert}, {cols} values each")
    d = os.path.join(MODELS, "real-ergo-mxfp4-rows")
    os.makedirs(d, exist_ok=True)
    save_file(out, os.path.join(d, "rows.safetensors"),
              metadata={"mx": mx_repo, "bf16": bf_repo, "layer": str(layer), "expert": str(expert)})
    print("wrote", os.path.join(d, "rows.safetensors"))


if __name__ == "__main__":
    main()
