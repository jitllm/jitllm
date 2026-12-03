#!/usr/bin/env python3
"""Build the Ergo fixture and record transformers' logits.

    $JITLLM_HF_PY scripts/ergogold.py [real-index.json]
    JITLLM_MODELS=/path/to/models ... (where the fixture goes)
    CV_TOK=... (default $JITLLM_MODELS/tok; the tokenizer is tok/ergo)

-> $JITLLM_MODELS/synth-hf-ergo/ and testdata/golden/hf/synth-hf-ergo.json

The oracle is transformers' OWN ErgoForCausalLM at toy size. Every parameter
and every buffer is randomised: the class initialises the residual gates to
zero, every RMSNorm and the routed experts' per-expert output norms to one and
the router's selection bias to zero, and each of those is the identity (or a
constant) of its feature. qk_scale, a buffer, is global_attention_scale's
square root, stated by the config, which sets it here.

The fixture is the PUBLISHED checkpoint's layout and names (tok_embeddings,
layers.N.attention.wqkv, feed_forward.gate_kernel stored [hidden, experts],
shared_up_proj and shared_down_proj stored [in, out], ...), its routed experts
MXFP4 as published: feed_forward.up_proj and down_proj uint8 [experts, out,
in/2], element 2i in the low nibble and 2i+1 in the high one, and beside each
an E8M0 <name>_scale uint8 [experts, out, in/32], value 2^(s-127), with
quantization_config {"quant_method": "mxfp4"}. That layout is the real
checkpoint's, held against its BF16 release through the converter's own
reader (scripts/mxfp4rows.py, convert.TestMXFP4PairsReadAReleasedCheckpoint):
one expert's rows decoded so are within MXFP4's rounding of the BF16 columns,
and with the nibbles swapped they are not.

transformers does not read that layout (its MXFP4 path knows only another
model's expert names; the model card sends transformers users to the BF16
release), so the golden reads the BF16 release's layout instead: the same
names with every routed expert dequantised by transformers' own MXFP4 decoder
(integrations.mxfp4._convert_moe_packed_tensors, its e2m1 table and
ldexp(s - 127)) over the fixture's very codes and scales. That twin is saved
and read back through transformers' conversion mapping, so the golden is the
layout on disk that the logits belong to.

The engine runs a quantized weight's dot on int8 activations, 32 to a
block at the block's largest magnitude over 127. Beside the reference's own
logits the golden records them with exactly that rounding on every MXFP4
dot's input and nothing else changed (q8), and the band between the two; the
engine is held to the q8 rows.

Every feature is inside the golden's 44 positions: a window of 8; a full
layer every third (a published 4 would hide a hardcoded period), NoPE and
scaled by global_attention_scale; two leading dense blocks; GQA 4:2; a
sigmoid top-3 of 8 with the selection bias and a routed scale of 2.5; the
shared expert 48 wide beside routed experts 32 wide and a dense MLP 96 wide.

Stored as published (bf16 matrices, f32 norms, gates, embeddings and
selection bias); the golden runs in float32 on the widened weights.

The tokenizer is Ergo's own ($CV_TOK/ergo).
"""
import json
import os
import re
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

import refenv  # where things are: environment variables only (docs/testing.md)

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = refenv.models()
TOKDIR = refenv.under("CV_TOK", "tok")
NAME = "synth-hf-ergo"
OUT = os.path.join(HERE, "..", "testdata", "golden", "hf")
NPOS, NLOGIT = 44, 256
PROMPT, NEW = 20, 12
GAIN, COND = 0.6, 1e-10
Q8 = 32
TEXTS = [
    "The capital of France is",
    " leading space and  double  spaces",
    "line one\nline two\ttab",
    "café naïve über 12345 \U0001F600 中文",
]
TOKFILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]

TEXT = dict(
    vocab_size=262144, hidden_size=64, num_hidden_layers=7, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, first_dense_intermediate_size=96, num_dense_blocks=2, moe_intermediate_size=32,
    shared_intermediate_size=48, num_experts=8, num_experts_per_tok=3, moe_routed_scaling_factor=2.5,
    max_position_embeddings=4096, rms_norm_eps=1e-5, sliding_window=8, global_attention_every_n_layers=3,
    global_attention_scale=1.6, pad_token_id=0, eos_token_id=1, bos_token_id=2, tie_word_embeddings=False)
THETA = 10000.0

# The published config.json's own keys beside the class's: read by nothing in
# the class, stated as the published file states them.
PUBLISHED = {"model_flavor": "synth", "moe_expert_output_rms_norm": True, "moe_latent_size": 0,
             "moe_load_balance_strategy": "deepseek", "moe_routing_method": "sigmoid_topk", "source_tp_size": 1,
             "torch_dtype": "bfloat16", "quantization_config": {"quant_method": "mxfp4"}}

# The published dtypes: these names are bf16, every other tensor f32.
BF16 = re.compile(r"(\.attention\.(wqkv|wo)\.weight|\.feed_forward\.(up|down)\.weight|\.gate_kernel"
                  r"|\.shared_(up|down)_proj|^output\.weight)$")
EXPERTS = re.compile(r"\.feed_forward\.(up|down)_proj$")

FP4 = [+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def build():
    from transformers import ErgoConfig, ErgoForCausalLM
    cfg = ErgoConfig(**TEXT, rope_parameters={"rope_type": "default", "rope_theta": THETA})
    cfg._attn_implementation = "eager"
    torch.manual_seed(20261202)
    return ErgoForCausalLM(cfg).float().eval(), cfg


def perturb(m, gain=GAIN):
    """Norms around one, the residual gates wide enough that their sigmoid
    spans most of (0, 1), every matrix at gain / sqrt(fan_in) (the routed
    experts' fan-in is their middle axis: the class multiplies x @ up), and
    the router's selection bias, a buffer."""
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("residual_gate.weight"):
                p.copy_(torch.randn_like(p) * 1.5)
            elif "norm" in n:
                p.copy_(torch.randn_like(p) * 0.3 + 1)
            elif n.endswith(("experts.up_proj", "experts.down_proj")):
                p.copy_(torch.randn_like(p) * gain / p.shape[-2] ** 0.5)
            elif p.dim() >= 2:
                p.copy_(torch.randn_like(p) * gain / p.shape[-1] ** 0.5)
            else:
                sys.exit(f"parameter {n} {tuple(p.shape)} is not classified: say what it is")
        nb = 0
        for n, b in m.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.copy_(torch.randn_like(b) * 0.1)
                nb += 1
            elif n.endswith(("_inv_freq", "_original_inv_freq")) or n.endswith("qk_scale"):
                continue
            elif b.is_floating_point() and b.numel() > 0:
                sys.exit(f"buffer {n} is not randomised: say what it is before building on it")
        if nb == 0:
            sys.exit("no selection bias found: the router's buffer moved")
        qs = [b for n, b in m.named_buffers() if n.endswith("qk_scale")]
        if not qs or any(abs(float(b) - TEXT["global_attention_scale"] ** 0.5) > 1e-7 for b in qs):
            sys.exit("qk_scale is not global_attention_scale's square root on the full layers")


def mxfp4(w):
    """Codes and E8M0 scales of w [..., out, in] in the published layout, the
    scale of each 32 the least power of two that brings its largest
    magnitude within e2m1's 6."""
    *lead, out, k = w.shape
    g = w.reshape(*lead, out, k // 32, 32).float()
    amax = g.abs().amax(-1).clamp_min(2.0 ** -100)
    s = torch.ceil(torch.log2(amax / 6.0)).clamp(-127, 127)
    x = g / torch.pow(2.0, s)[..., None]
    lut = torch.tensor(FP4[:8])
    code = (x.abs()[..., None] - lut).abs().argmin(-1)
    code = code + 8 * (x < 0).long()
    code = code.reshape(*lead, out, k)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, (s + 127).to(torch.uint8)


def decoded(packed, scale):
    """transformers' own MXFP4 decode of the published layout: [..., out,
    in/2] codes as [..., out, in/32, 16] blocks, low nibble first, scaled by
    ldexp(s - 127), and transposed to the class's [experts, in, out]."""
    from transformers.integrations.mxfp4 import _convert_moe_packed_tensors
    *lead, out, half = packed.shape
    blocks = packed.reshape(*lead, out, half // 16, 16)
    return _convert_moe_packed_tensors(blocks, scale, dtype=torch.float32)


def quantize_experts(m):
    """Every routed expert's weights become MXFP4 codes, and the model's
    weights their decode by transformers: the golden's experts are exactly
    what the fixture's codes say."""
    codes = {}
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("experts.up_proj", "experts.down_proj")):
                packed, scale = mxfp4(p.transpose(1, 2).contiguous())
                p.copy_(decoded(packed, scale))
                codes[n] = (packed, scale)
    if not codes:
        sys.exit("no routed experts found")
    return codes


def fp32_kept(m, n):
    keep = getattr(m, "_keep_in_fp32_modules_strict", None) or []
    return any(re.search(r"(^|\.)" + re.escape(k) + r"($|\.)", n) for k in keep)


def to_bf16(m):
    """Round every weight the published checkpoint stores in bf16 (the
    router's is, though the class keeps it in float32); the model stays
    float32, so the golden is the stored values widened."""
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("mlp.gate.linear.weight") or not fp32_kept(m, n):
                p.copy_(p.to(torch.bfloat16).float())


def wide(f):
    """Runs f with the class's float32 casts (.float(), .to(float32), a
    float32 softmax or allocation) made float64, so the float64 run is
    float64 throughout."""
    import torch.nn.functional as fn
    w = lambda x: torch.float64 if x is torch.float32 else x
    kept = [(torch.Tensor, "to"), (fn, "softmax")] + [(torch, n) for n in (
        "zeros_like", "ones_like", "empty_like", "zeros", "ones", "empty", "full", "arange")]
    saved = [(o, n, getattr(o, n)) for o, n in kept]
    own = torch.Tensor.__dict__.get("float")
    for o, n, g in saved:
        setattr(o, n, (lambda g: lambda *a, **k: g(*[w(x) for x in a], **{q: w(v) for q, v in k.items()}))(g))
    to = saved[0][2]
    torch.Tensor.float = lambda self, *a, **k: to(self, torch.float64)
    try:
        return f()
    finally:
        for o, n, g in saved:
            setattr(o, n, g)
        if own is None:
            del torch.Tensor.float
        else:
            torch.Tensor.float = own


def conditioning(m, ids):
    """The reference's own float32 rounding against its float64 run of the
    same weights, worst NMSE over the golden's head, and how many routes
    differ between them."""
    import copy

    def calls(mm):
        routes = []
        hs = [sub.register_forward_hook(lambda mod_, a, r: routes.append(r[2].sort(-1).values))
              for sub in mm.modules() if type(sub).__name__.endswith("TopkRouter")]
        with torch.no_grad():
            lg = mm(torch.tensor([ids]), use_cache=False).logits[0]
        for h in hs:
            h.remove()
        return lg, routes

    def nmse(a, b):
        a, b = a[:, :NLOGIT].double(), b[:, :NLOGIT].double()
        return float((((a - b) ** 2).sum(-1) / (b ** 2).sum(-1)).max())

    a, ra = calls(m)
    d = copy.deepcopy(m)
    d.set_experts_implementation("eager")
    b, rb = wide(lambda: calls(d.double()))
    if b.dtype != torch.float64:
        sys.exit("the float64 run narrowed somewhere: its conditioning says nothing")
    flips = sum(int((x != y).any(-1).sum()) for x, y in zip(ra, rb))
    print(f"  routes differing from float64's: {flips} of {sum(int(x.shape[0]) for x in rb)}")
    return nmse(a, b)


def stats(m, ids):
    """That the routing is not degenerate: each expert picked somewhere, and
    the selection bias changing a pick (the bias is load-bearing)."""
    seen, moved = set(), 0

    def hook(mod_, args, out):
        nonlocal moved
        x = args[0].reshape(-1, mod_.linear.in_features)
        scores = mod_.linear(x).sigmoid()
        plain = scores.topk(mod_.top_k).indices.sort(-1).values
        biased = out[2].sort(-1).values
        moved += int((plain != biased).any(-1).sum())
        seen.update(int(e) for e in biased.flatten())

    hs = [sub.register_forward_hook(hook) for sub in m.modules() if type(sub).__name__ == "ErgoTopkRouter"]
    with torch.no_grad():
        m(torch.tensor([ids]), use_cache=False)
    for h in hs:
        h.remove()
    print(f"  experts picked {sorted(seen)}; rows whose pick the selection bias moves: {moved}")
    if len(seen) < TEXT["num_experts"] or moved == 0:
        sys.exit("the routing is degenerate: a gate cannot see it")


def golden_rows(m, ids):
    with torch.no_grad():
        return m(torch.tensor([ids]), use_cache=False).logits[0].float()


def q8(x):
    """x with each 32 of a row rounded to an int8 code at its largest
    magnitude over 127: the precision the engine runs a quantized weight's
    dot at, its activations int8 in blocks of 32."""
    y = x.reshape(-1, Q8)
    d = y.abs().amax(-1, keepdim=True) / 127
    return (torch.round(y / torch.where(d > 0, d, 1)) * d).reshape(x.shape)


def q8_rows(m, ids):
    """The reference's logits with every MXFP4 dot's input (the routed
    experts' up and down projections) rounded as q8 says; nothing else
    changes."""
    from transformers.models.ergo import modeling_ergo as me
    m.set_experts_implementation("eager")
    orig = me.ErgoExpertProjections.forward

    def forward(self, hidden_states, top_k_index, top_k_weights):
        top_k_index = top_k_index.squeeze(-1)
        out = torch.zeros_like(hidden_states)
        for e in top_k_index.unique():
            if e < self.num_experts:
                sel = top_k_index == e
                h = self.act_fn(q8(hidden_states[sel]) @ self.up_proj[e])
                out[sel] = q8(h) @ self.down_proj[e]
        return out

    me.ErgoExpertProjections.forward = forward
    try:
        return golden_rows(m, ids)
    finally:
        me.ErgoExpertProjections.forward = orig


def published_config(cfg):
    c = {"architectures": ["ErgoForCausalLM"], "model_type": "ergo"}
    for k, v in TEXT.items():
        c[k] = v
    c["local_attention_window"] = c.pop("sliding_window")
    c["rope_theta"] = THETA
    c["intermediate_size"] = TEXT["moe_intermediate_size"]
    c.update(PUBLISHED)
    return dict(sorted(c.items()))


def check_names(keys, index):
    if not index:
        return
    real = json.load(open(index))["weight_map"]
    shape = lambda k: re.sub(r"\.\d+(\.|$)", r".N\1", k)
    want, have = {shape(k) for k in real}, {shape(k) for k in keys}
    if have - want or want - have:
        sys.exit(f"names departing from the published checkpoint:\n  only ours {sorted(have - want)}\n"
                 f"  only theirs {sorted(want - have)}")
    print("  every tensor name is the published checkpoint's")


def main(index):
    from transformers import AutoConfig, ErgoForCausalLM
    m, cfg = build()
    perturb(m)
    to_bf16(m)
    codes = quantize_experts(m)
    ids = [(i * 7919 + 13) % 32000 for i in range(NPOS)]
    stats(m, ids)
    c32 = conditioning(m, ids)
    print(f"  float32 against float64: worst NMSE {c32:.2e}")
    if c32 > COND:
        sys.exit(f"the fixture amplifies rounding: float32 reads {c32:.2e} against float64, above {COND:.0e}")
    mem = golden_rows(m, ids)

    # The BF16 release's layout, read back through transformers.
    twin = os.path.join(MODELS, NAME + ".bf16-twin")
    shutil.rmtree(twin, ignore_errors=True)
    m.save_pretrained(twin)
    r = ErgoForCausalLM.from_pretrained(twin, dtype=torch.float32, use_kernels=False).eval()
    r.config._attn_implementation = "eager"
    lg = golden_rows(r, ids)
    drift = float((lg - mem).abs().max())
    if drift > 1e-5:
        sys.exit(f"the twin read back computes another model: max |dlogit| {drift}")
    print(f"  twin read back: max |dlogit| {drift:.2e}")

    # The published layout: the twin's tensors, the experts as their codes.
    d = os.path.join(MODELS, NAME)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    sd = {}
    for f in sorted(os.listdir(twin)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(twin, f)))
    out, used = {}, set()
    for k, v in sd.items():
        if EXPERTS.search(k):
            li = int(k.split(".")[1])
            proj = k.rsplit(".", 1)[1]
            packed, scale = codes[f"model.layers.{li}.mlp.experts.{proj}"]
            used.add((li, proj))
            if not torch.equal(decoded(packed, scale), v.float()):
                sys.exit(f"{k}: the twin's experts are not the codes' decode")
            out[k], out[k + "_scale"] = packed.contiguous(), scale.contiguous()
        else:
            out[k] = v.to(torch.bfloat16 if BF16.search(k) else torch.float32).contiguous()
    if len(used) != len(codes):
        sys.exit(f"{len(codes)} expert weights quantized, {len(used)} written")
    save_file(out, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    json.dump(published_config(cfg), open(os.path.join(d, "config.json"), "w"), indent=2)
    for f in TOKFILES:
        src = os.path.join(TOKDIR, "ergo", f)
        if not os.path.exists(src):
            sys.exit(f"no {src}: the fixture's tokenizer is Ergo's own")
        shutil.copy(src, d)
    dtypes = {}
    for v in out.values():
        dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + 1
    print("  stored dtypes", dtypes)
    check_names(list(out), index)
    shutil.rmtree(twin)

    rc = AutoConfig.from_pretrained(d)
    for k in list(TEXT) + ["layer_types", "mlp_layer_types", "rope_parameters"]:
        if getattr(rc, k) != getattr(cfg, k):
            sys.exit(f"config.json reads back {k}={getattr(rc, k)!r}, the class built {getattr(cfg, k)!r}")
    try:
        q = ErgoForCausalLM.from_pretrained(d, dtype=torch.float32, use_kernels=False).eval()
        q.config._attn_implementation = "eager"
        qd = float((golden_rows(q, ids) - lg).abs().max())
        print(f"  transformers read the MXFP4 layout itself: max |dlogit| {qd:.3g} against the golden")
    except Exception as e:  # noqa: BLE001 -- reported, not relied on
        print(f"  transformers does not read the MXFP4 layout: {type(e).__name__}: {str(e)[:160]}")

    # The reference's own cached decode, against its own full pass.
    with torch.no_grad():
        g = r.generate(torch.tensor([ids[:PROMPT]]), max_new_tokens=NEW, do_sample=False,
                       use_cache=True, eos_token_id=None, pad_token_id=0)[0, PROMPT:].tolist()
        full = golden_rows(r, ids[:PROMPT] + g)
    tf = [int(x) for x in full[PROMPT - 1:-1].argmax(-1)]
    if tf != g:
        sys.exit(f"the reference's cached decode {g} is not its own full pass {tf}")

    row = lambda x: {"argmax": int(x.argmax()), "max": float(x.max()), "lse": float(torch.logsumexp(x, 0)),
                     "head": [round(float(v), 7) for v in x[:NLOGIT]]}
    rows = [row(x) for x in lg]
    lq = q8_rows(r, ids)
    band = float((((lq[:, :NLOGIT].double() - lg[:, :NLOGIT].double()) ** 2).sum(-1) /
                  (lg[:, :NLOGIT].double() ** 2).sum(-1)).max())
    print(f"  the int8 activations' band against the reference: worst NMSE {band:.2e}")
    tk = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    toks = []
    for x in TEXTS:
        e = tk.encode(x).ids
        toks.append({"text": x, "ids": e, "dec": tk.decode(e, skip_special_tokens=True)})
    size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".safetensors"))
    rec = {"dir": NAME, "ids": ids, "vocab": rc.vocab_size, "pos": rows, "tok": toks, "bytes": size,
           "greedy": {"prompt": ids[:PROMPT], "tokens": g},
           "q8": {"block": Q8, "band": band, "pos": [row(x) for x in lq]}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(os.path.join(OUT, NAME + ".json"), "w"))
    print(NAME, "argmax", [x["argmax"] for x in rows], "greedy", g)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
