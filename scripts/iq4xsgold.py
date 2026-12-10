#!/usr/bin/env python3
"""Write format/quant/testdata/iq4_xs.json: IQ4_XS blocks and gguf-py's decoding of them.

The oracle for quant's IQ4_XS decoder is an implementation that is not ours --
the gguf package's IQ4_XS.dequantize_blocks. Run it with the HF reference venv:

    $JITLLM_HF_PY scripts/iq4xsgold.py [model.gguf]

Blocks: every code in every slot, every six-bit scale in every sub-block, at a
sweep of d that reaches subnormal, the largest finite half and negatives, plus
the first blocks of a real IQ4_XS tensor when a GGUF is given.
"""
import json
import struct
import sys

import numpy as np
from gguf.quants import IQ4_XS

halves = [0x3C00, 0x3800, 0x0001, 0x03FF, 0x0400, 0x1000, 0x2E00, 0x7BFF, 0x5000, 0xBC00, 0xB800, 0x8001, 0xC400, 0x0000]
blocks = []
for i, d in enumerate(halves):
    for rot in range(4):
        ls = [(8 * rot + 8 * i + 7 * s) % 64 for s in range(8)]
        sh = sum((v >> 4) << (2 * s) for s, v in enumerate(ls))
        sl = bytes((ls[2 * j] & 0xF) | ((ls[2 * j + 1] & 0xF) << 4) for j in range(4))
        qs = b""
        for s in range(8):
            q = [(l + rot + s + i) % 16 for l in range(32)]
            qs += bytes(q[l] | (q[l + 16] << 4) for l in range(16))
        blocks.append(struct.pack("<HH", d, sh) + sl + qs)

src = "synthetic only"
if len(sys.argv) > 1:
    from gguf import GGUFReader

    r = GGUFReader(sys.argv[1])
    t = next(t for t in r.tensors if t.tensor_type.name == "IQ4_XS")
    raw = bytes(np.asarray(t.data).reshape(-1).view(np.uint8)[: 136 * 32])
    blocks += [raw[i : i + 136] for i in range(0, len(raw), 136)]
    src = t.name

arr = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(-1, 136)
with np.errstate(over="ignore"):
    vals = IQ4_XS.dequantize_blocks(arr).astype(np.float32).reshape(-1)
out = {
    "source": "gguf-py IQ4_XS.dequantize_blocks; real blocks from " + src,
    "blocks": b"".join(blocks).hex(),
    "bits": [int(v) for v in vals.view(np.uint32)],
}
json.dump(out, open("format/quant/testdata/iq4_xs.json", "w"))
print(len(blocks), "blocks")
