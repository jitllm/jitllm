#!/usr/bin/env python3
"""Record the marker layout Idefics3Processor writes for a picture, once.
-> testdata/golden/idefics3/markers.json

  $JITLLM_HF_PY scripts/idefics3markers.py <processor dir> <picture.png>...

THE ORACLE FOR idefics3's GRID (convert/projectors.json). The processor dir
is a publisher's tokenizer and processor files (ibm-granite/granite-docling-258M:
size.longest_edge 2048 over max_image_size.longest_edge 512, a vocabulary
whose markers stop at <row_4_col_4>). For each picture named, and a black
picture of each size of a sweep (square, wide, tall, a pixel a side, past
the longest edge), the token ids transformers' Idefics3Processor expands
"<image>" to: each tile's <fake_token_around_image><row_R_col_C> and its
image tokens, a newline after each row, then the global view; a run of n
image tokens is written as -n.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIZES = [(640, 488), (488, 640), (512, 512), (2048, 2048), (100, 3000), (3000, 100), (1, 1), (1, 2000),
         (1023, 517), (777, 1999), (4000, 3000), (515, 2048), (33, 34), (1537, 1)]


def main():
    import transformers
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(sys.argv[1], use_fast=False)
    pictures = [(os.path.basename(p), Image.open(p).convert("RGB")) for p in sys.argv[2:]]
    pictures += [("black %dx%d" % (w, h), Image.fromarray(np.zeros((h, w, 3), np.uint8))) for w, h in SIZES]
    image = proc.tokenizer.convert_tokens_to_ids("<image>")
    out = []
    for name, img in pictures:
        got = proc(text="<image>", images=[[img]], add_special_tokens=False)
        ids = []
        for x in got["input_ids"][0]:
            if int(x) != image:
                ids.append(int(x))
            elif ids and ids[-1] < 0:
                ids[-1] -= 1
            else:
                ids.append(-1)
        out.append({"name": name, "w": img.width, "h": img.height, "ids": ids})
    path = os.path.join(ROOT, "testdata", "golden", "idefics3", "markers.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"transformers": transformers.__version__, "pictures": out}, fh, indent=1)
        fh.write("\n")
    print("wrote", path, len(out), "pictures", file=sys.stderr)


if __name__ == "__main__":
    main()
