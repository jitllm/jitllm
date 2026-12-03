#!/usr/bin/env python3
"""Cut Ergo's MXFP4 release to its first blocks and record transformers' logits
over a real prompt.

    $JITLLM_HF_PY scripts/ergorealgold.py SRC DST [NLAYER [f64]]

SRC is the release (huggingface.co/Amazon-FMR/Ergo). DST/Ergo-cut<NLAYER> gets
its first NLAYER blocks (4: block 0 dense, 1 and 2 sliding, 3 full and without
a rotary), the embeddings, the final norm and the head, every tensor as the
release stores it (names, dtypes, the routed experts' MXFP4 codes and E8M0
scales), and the release's config.json stating NLAYER blocks.
DST/Ergo-cut<NLAYER>.golden gets ids.json and three [positions, vocab] float32
files of logits over the first NPOS tokens of the release's own README, past
the 512-token window:

  plain.f32  transformers' ErgoForCausalLM in float32 on the stored values
             widened, each routed expert its codes decoded by transformers' own
             MXFP4 decoder;
  q8.f32     the same with every MXFP4 dot's input rounded to int8 in blocks of
             32 at the block's largest magnitude over 127, the precision the
             engine runs a quantized weight's dot at (scripts/ergogold.py);
  bf16.f32   the class at the release's bfloat16: the precision band a
             float32 engine is to sit far inside;
  q8f64.f32  (f64, a run of its own over the twin a run left) q8.f32's rule
             computed in float64: how far float32 rounding alone moves the
             int8 run, its rounding steps being discontinuous.

transformers does not read the MXFP4 layout under these names, so the
reference loads a twin in the BF16 release's layout (the experts decoded,
[experts, in, out]) through its own conversion mapping, kept beside the cut
for the f64 run (delete it after); a cut and a twin a run left whole are
reused. The float32 rows are
written before the bfloat16 run, which is slow on a host without bfloat16
arithmetic. The experts stay bfloat16 in memory, which holds every MXFP4 value
exactly, and are widened one at a time in the dot.
"""
import json
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

NPOS, Q8, CHUNK = 640, 32, 32
TOKFILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
            "tokenizer.model"]
EXPERTS = re.compile(r"^layers\.\d+\.feed_forward\.(up|down)_proj$")
BF16_OK = re.compile(r"(self_attn\.(q|k|v|o|qkv)_proj|\.mlp\.(up|down)_proj|shared_experts\.(up|down)_proj"
                     r"|experts\.(up|down)_proj|lm_head)\.?")


def block(k):
    m = re.match(r"layers\.(\d+)\.", k)
    return int(m.group(1)) if m else -1


def write(dst, groups, read):
    os.makedirs(dst)
    wm, total = {}, 0
    for i, (g, names) in enumerate(groups):
        fname = f"model-{i + 1:05d}-of-{len(groups):05d}.safetensors"
        ts = {}
        for k in names:
            for k2, v in read(k):
                ts[k2] = v.contiguous()
                total += v.numel() * v.element_size()
                wm[k2] = fname
        save_file(ts, os.path.join(dst, fname), metadata={"format": "pt"})
        print(f"  {os.path.basename(dst)}: {fname} ({g}) {len(ts)} tensors", flush=True)
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)


def decoded(packed, scale):
    """transformers' MXFP4 decode, [E, out, in/2] codes to the class's [E, in, out], in bfloat16 (exact)."""
    from transformers.integrations.mxfp4 import _convert_moe_packed_tensors
    out = []
    for e0 in range(0, packed.shape[0], CHUNK):
        p, s = packed[e0:e0 + CHUNK], scale[e0:e0 + CHUNK]
        e, o, half = p.shape
        f = _convert_moe_packed_tensors(p.reshape(e, o, half // 16, 16), s, dtype=torch.float32)
        b = f.to(torch.bfloat16)
        if not torch.equal(b.float(), f):
            sys.exit("an MXFP4 value bfloat16 does not hold")
        out.append(b)
    return torch.cat(out)


def q8(x):
    y = x.reshape(-1, Q8)
    d = y.abs().amax(-1, keepdim=True) / 127
    return (torch.round(y / torch.where(d > 0, d, 1)) * d).reshape(x.shape)


def experts_forward(round_, dtype=torch.float32):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        top_k_index = top_k_index.squeeze(-1)
        out = torch.zeros_like(hidden_states)
        for e in top_k_index.unique():
            if e < self.num_experts:
                sel = top_k_index == e
                h = self.act_fn(round_(hidden_states[sel]) @ self.up_proj[e].to(dtype))
                out[sel] = round_(h) @ self.down_proj[e].to(dtype)
        return out
    return forward


def rows(m, ids):
    with torch.no_grad():
        return m(torch.tensor([ids]), use_cache=False).logits[0].float()


def nmse(a, b):
    a, b = a.double(), b.double()
    return ((a - b) ** 2).sum(-1) / (b ** 2).sum(-1)


def wide(m, ids, gold):
    """The int8 run in float64, against the float32 one on disk. The class
    casts to float32 in its norms, softmax, router and head; for this run
    each of those casts is to float64."""
    import torch.nn.functional as F
    from transformers.models.ergo import modeling_ergo as me
    for k, p in m.named_parameters():
        if not k.endswith(("experts.up_proj", "experts.down_proj")):
            p.data = p.data.double()
    for k, b in m.named_buffers():
        if b.is_floating_point():
            b.data = b.data.double()
    orig, fl, sm = me.ErgoExpertProjections.forward, torch.Tensor.float, F.softmax

    def softmax(x, dim=None, _stacklevel=3, dtype=None):
        return sm(x, dim=dim, dtype=torch.float64 if dtype in (torch.float32, None) else dtype)

    try:
        me.ErgoExpertProjections.forward = experts_forward(q8, torch.float64)
        torch.Tensor.float = lambda self, *a, **k: self.double()
        F.softmax = softmax
        with torch.no_grad():
            lw = m(torch.tensor([ids]), use_cache=False).logits[0]
    finally:
        me.ErgoExpertProjections.forward, torch.Tensor.float, F.softmax = orig, fl, sm
    if lw.dtype != torch.float64 or not torch.isfinite(lw).all():
        sys.exit(f"the float64 run's rows are {lw.dtype}, or not finite")
    vocab = lw.shape[1]
    lq = torch.from_numpy(__import__("numpy").fromfile(os.path.join(gold, "q8.f32"), dtype="<f4")).reshape(-1, vocab)
    e = nmse(lq, lw)
    print(f"  int8 run, float32 against float64: worst NMSE {float(e.max()):.3e}, median {float(e.median()):.3e}, "
          f"top-1 {int((lq.argmax(-1) == lw.argmax(-1)).sum())}/{len(ids)}", flush=True)
    lw.float().contiguous().numpy().astype("<f4").tofile(os.path.join(gold, "q8f64.f32"))


def main(src, dst, n, stage=None):
    from transformers import ErgoForCausalLM
    from transformers.models.ergo import modeling_ergo as me
    name = f"Ergo-cut{n}"
    cut, twin, gold = (os.path.join(dst, name + s) for s in ("", ".bf16-twin", ".golden"))
    if stage is None:
        shutil.rmtree(gold, ignore_errors=True)
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    keys = sorted(k for k in idx if block(k) < n)
    groups = [("top", [k for k in keys if block(k) < 0])] + [(f"block {i}", [k for k in keys if block(k) == i])
                                                             for i in range(n)]
    handles = {}

    def stored(k):
        f = idx[k]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), "pt")
        return handles[f].get_tensor(k)

    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["num_hidden_layers"] = n
    if not os.path.exists(os.path.join(cut, "config.json")):
        shutil.rmtree(cut, ignore_errors=True)
        write(cut, groups, lambda k: [(k, stored(k))])
        for f in TOKFILES:
            if os.path.exists(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), cut)
        json.dump(cfg, open(os.path.join(cut, "config.json"), "w"), indent=2)

    def twinned(k):
        if k.endswith("_scale") and EXPERTS.match(k[:-len("_scale")]):
            return []
        v = stored(k)
        return [(k, decoded(v, stored(k + "_scale")) if EXPERTS.match(k) else v)]

    if not os.path.exists(os.path.join(twin, "config.json")):
        shutil.rmtree(twin, ignore_errors=True)
        write(twin, groups, twinned)
        tc = dict(cfg)
        tc.pop("quantization_config")
        json.dump(tc, open(os.path.join(twin, "config.json"), "w"), indent=2)
    handles.clear()

    m = ErgoForCausalLM.from_pretrained(twin, dtype=torch.bfloat16, use_kernels=False).eval()
    m.config._attn_implementation = "eager"
    print("  layer types", m.config.layer_types[:n], "window", m.config.sliding_window, flush=True)
    for k, p in m.named_parameters():
        if p.dtype == torch.bfloat16 and not BF16_OK.search(k):
            sys.exit(f"{k} loaded as bfloat16, stored as float32 in the release")
    for k, b in m.named_buffers():
        if b.dtype == torch.bfloat16:
            sys.exit(f"buffer {k} is bfloat16")
    first = next(i for i in range(n) if hasattr(m.model.layers[i].mlp, "experts"))
    up = m.model.layers[first].mlp.experts.up_proj
    with safe_open(os.path.join(src, idx[f"layers.{first}.feed_forward.up_proj"]), "pt") as f:
        codes = f.get_slice(f"layers.{first}.feed_forward.up_proj")[:2]
    with safe_open(os.path.join(src, idx[f"layers.{first}.feed_forward.up_proj_scale"]), "pt") as f:
        scales = f.get_slice(f"layers.{first}.feed_forward.up_proj_scale")[:2]
    if not torch.equal(up[:2], decoded(codes, scales)):
        sys.exit("the reference's experts are not the release's codes decoded")

    tk = Tokenizer.from_file(os.path.join(cut, "tokenizer.json"))
    ids = tk.encode(open(os.path.join(src, "README.md")).read()).ids
    if len(ids) < NPOS:
        sys.exit(f"the README is {len(ids)} tokens, fewer than {NPOS}")
    ids = ids[:NPOS]

    if stage == "f64":
        wide(m, ids, gold)
        return
    halves = [k for k, p in m.named_parameters()
              if p.dtype == torch.bfloat16 and not k.endswith(("experts.up_proj", "experts.down_proj"))]
    params = dict(m.named_parameters())
    for k in halves:
        params[k].data = params[k].data.float()
    orig = me.ErgoExpertProjections.forward
    t0 = time.time()
    try:
        me.ErgoExpertProjections.forward = experts_forward(lambda x: x)
        lg = rows(m, ids)
        me.ErgoExpertProjections.forward = experts_forward(q8)
        lq = rows(m, ids)
    finally:
        me.ErgoExpertProjections.forward = orig
    print(f"  float32 runs: {time.time() - t0:.0f} s", flush=True)
    os.makedirs(gold)
    band = {}

    def keep(f, a, what):
        if not torch.isfinite(a).all():
            sys.exit(f"{f}: a reference row is not finite")
        a.contiguous().numpy().astype("<f4").tofile(os.path.join(gold, f))
        if a is not lg:
            e = nmse(a, lg)
            band[what] = {"worst_nmse": float(e.max()), "median_nmse": float(e.median()),
                          "top1_agree": int((a.argmax(-1) == lg.argmax(-1)).sum())}
        json.dump({"ids": ids, "nlayer": n, "vocab": lg.shape[1], "prompt": "README.md of the release",
                   "against_plain": band}, open(os.path.join(gold, "ids.json"), "w"))
        print(f"  {f}", json.dumps(band.get(what)), flush=True)

    keep("plain.f32", lg, "plain")
    keep("q8.f32", lq, "q8")
    for k in halves:
        params[k].data = params[k].data.to(torch.bfloat16)
    t0 = time.time()
    lb = rows(m, ids)
    print(f"  bfloat16 class run: {time.time() - t0:.0f} s", flush=True)
    keep("bf16.f32", lb, "bf16")



if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4, *sys.argv[4:5])
