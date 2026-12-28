#!/usr/bin/env python3
"""Write format/quant/testdata/<type>.json for the grid types: blocks and gguf-py's decoding of them.

The oracle for quant's IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M
decoders is an implementation that is not ours -- the gguf package's
dequantize_blocks. Run it with the HF reference venv:

    $JITLLM_HF_PY scripts/iqgold.py [dir holding Qwen3-0.6B-pure-<type>.gguf]

Blocks: every grid entry in some group, every sign field, every scale and
both delta signs, at a sweep of d that reaches subnormal, the largest finite
half and negatives, over bytes otherwise drawn from a fixed seed; plus the
first blocks of a real tensor of the type when a directory is given.
"""
import json
import os
import struct
import sys

import numpy as np
import gguf.quants as gq

halves = [0x3C00, 0x3800, 0x0001, 0x03FF, 0x0400, 0x1000, 0x2E00, 0x7BFF, 0x5000, 0xBC00, 0xB800, 0x8001, 0xC400, 0x0000]
NBLK = 64


def put(b, bit, width, v):
    """Write v into bits [bit, bit+width) of bytearray b, little-endian."""
    for i in range(width):
        byte, off = (bit + i) // 8, (bit + i) % 8
        b[byte] = (b[byte] & ~(1 << off)) | (((v >> i) & 1) << off)


def iq2xxs(n, b):
    for g in range(32):
        ib, l = g // 4, g % 4
        put(b, 16 + 64 * ib + 8 * l, 8, (32 * n + g) % 256)
        put(b, 16 + 64 * ib + 32 + 7 * l, 7, (32 * n + 5 * g) % 128)
    for ib in range(8):
        put(b, 16 + 64 * ib + 60, 4, (n + ib) % 16)


def iq2xs(n, b):
    for g in range(32):
        put(b, 16 + 16 * g, 9, (32 * n + g) % 512)
        put(b, 16 + 16 * g + 9, 7, (32 * n + 5 * g) % 128)
    for s in range(16):
        put(b, 16 + 512 + 4 * s, 4, (n + s) % 16)


def iq2s(n, b):
    for g in range(32):
        i = (32 * n + g) % 1024
        put(b, 16 + 8 * g, 8, i & 255)
        put(b, 16 + 512 + 2 * g, 2, i >> 8)
        put(b, 16 + 256 + 8 * g, 8, (32 * n + 7 * g) % 256)
    for s in range(16):
        put(b, 16 + 576 + 4 * s, 4, (n + s) % 16)


def iq3xxs(n, b):
    for g in range(64):
        put(b, 16 + 8 * g, 8, (64 * n + g) % 256)
    for t in range(32):
        put(b, 16 + 512 + 32 * (t // 4) + 7 * (t % 4), 7, (32 * n + 5 * t) % 128)
    for s in range(8):
        put(b, 16 + 512 + 32 * s + 28, 4, (n + s) % 16)


def iq3s(n, b):
    for g in range(64):
        i = (64 * n + g) % 512
        put(b, 16 + 8 * g, 8, i & 255)
        put(b, 16 + 512 + g, 1, i >> 8)
    for t in range(32):
        put(b, 16 + 576 + 8 * t, 8, (32 * n + 7 * t) % 256)
    for s in range(8):
        put(b, 16 + 832 + 4 * s, 4, (n + s) % 16)


def iq1s(n, b):
    for g in range(32):
        i = (32 * n + g) % 2048
        put(b, 16 + 8 * g, 8, i & 255)
        put(b, 16 + 256 + 16 * (g // 4) + 3 * (g % 4), 3, i >> 8)
    for s in range(8):
        put(b, 16 + 256 + 16 * s + 12, 3, (n + s) % 8)
        put(b, 16 + 256 + 16 * s + 15, 1, (n + s) % 2)


def iq1m(n, b):
    for g in range(32):
        i = (32 * n + g) % 2048
        put(b, 8 * g, 8, i & 255)
        put(b, 256 + 4 * g, 3, i >> 8)
        put(b, 256 + 4 * g + 3, 1, (n + g) % 2)
    for s in range(16):
        put(b, 384 + 16 * (s // 4) + 3 * (s % 4), 3, (n + s) % 8)


# name, block bytes, the field writer, whether d leads the block
types = [
    ("IQ2_XXS", 66, iq2xxs, True),
    ("IQ2_XS", 74, iq2xs, True),
    ("IQ2_S", 82, iq2s, True),
    ("IQ3_XXS", 98, iq3xxs, True),
    ("IQ3_S", 110, iq3s, True),
    ("IQ1_S", 50, iq1s, True),
    ("IQ1_M", 56, iq1m, False),
]

real = sys.argv[1] if len(sys.argv) > 1 else ""
rng = np.random.default_rng(7)
for name, bb, fill, lead in types:
    blocks = []
    for n in range(NBLK):
        b = bytearray(rng.integers(0, 256, bb, dtype=np.uint8).tobytes())
        fill(n, b)
        h = halves[n % len(halves)]
        if lead:
            b[0:2] = struct.pack("<H", h)
        else:
            for i in range(4):
                put(b, 8 * (48 + 2 * i) + 12, 4, (h >> (4 * i)) & 15)
        blocks.append(bytes(b))
    src = "synthetic only"
    path = os.path.join(real, "Qwen3-0.6B-pure-%s.gguf" % name)
    if real and os.path.exists(path):
        from gguf import GGUFReader

        r = GGUFReader(path)
        t = next(t for t in r.tensors if t.tensor_type.name == name)
        raw = bytes(np.asarray(t.data).reshape(-1).view(np.uint8)[: bb * 32])
        blocks += [raw[i : i + bb] for i in range(0, len(raw), bb)]
        src = t.name
    arr = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(-1, bb)
    q = getattr(gq, name)
    q.init_grid()
    with np.errstate(over="ignore"):
        vals = q.dequantize_blocks(arr).astype(np.float32).reshape(-1)
    out = {
        "source": "gguf-py %s.dequantize_blocks; real blocks from %s" % (name, src),
        "blocks": b"".join(blocks).hex(),
        "bits": [int(v) for v in vals.view(np.uint32)],
    }
    json.dump(out, open("format/quant/testdata/%s.json" % name.lower(), "w"))
    print(name, len(blocks), "blocks,", src)
