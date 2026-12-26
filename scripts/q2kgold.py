#!/usr/bin/env python3
"""Write format/quant/testdata/q2_k.json: Q2_K blocks and gguf-py's decoding of them.

The oracle for quant's Q2_K decoder is an implementation that is not ours --
the gguf package's Q2_K.dequantize_blocks. Run it with the HF reference venv:

    $JITLLM_HF_PY scripts/q2kgold.py [model.gguf]

Blocks: every code in every slot, every four-bit scale and minimum in every
sub-block, at a sweep of d and dmin that reaches subnormal, the largest finite
half and negatives, plus the first blocks of a real Q2_K tensor when a GGUF is
given.
"""
import json
import struct
import sys

import numpy as np
from gguf.quants import Q2_K

halves = [0x3C00, 0x3800, 0x0001, 0x03FF, 0x0400, 0x1000, 0x2E00, 0x7BFF, 0x5000, 0xBC00, 0xB800, 0x8001, 0xC400, 0x0000]
blocks = []
for i, d in enumerate(halves):
    dmin = halves[(i + 5) % len(halves)]
    for rot in range(4):
        sc = bytes(((s + rot + i) % 16) | (((3 * s + 2 * rot + i) % 16) << 4) for s in range(16))
        qs = bytes(sum(((l + j + rot + i) % 4) << (2 * j) for j in range(4)) for l in range(64))
        blocks.append(sc + qs + struct.pack("<HH", d, dmin))

src = "synthetic only"
if len(sys.argv) > 1:
    from gguf import GGUFReader

    r = GGUFReader(sys.argv[1])
    t = next(t for t in r.tensors if t.tensor_type.name == "Q2_K")
    raw = bytes(np.asarray(t.data).reshape(-1).view(np.uint8)[: 84 * 32])
    blocks += [raw[i : i + 84] for i in range(0, len(raw), 84)]
    src = t.name

arr = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(-1, 84)
with np.errstate(over="ignore"):
    vals = Q2_K.dequantize_blocks(arr).astype(np.float32).reshape(-1)
out = {
    "source": "gguf-py Q2_K.dequantize_blocks; real blocks from " + src,
    "blocks": b"".join(blocks).hex(),
    "bits": [int(v) for v in vals.view(np.uint32)],
}
json.dump(out, open("format/quant/testdata/q2_k.json", "w"))
print(len(blocks), "blocks")
